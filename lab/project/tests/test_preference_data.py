"""CH26: schema, holding out, and tests of the consistency of the two preference branches."""
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import torch
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.instruction_data import load_instruction_splits
from arabic_llm.preference_data import (
    PreferenceRecord, load_preference_splits, read_preference_jsonl,
    validate_preference_splits, collate_preference_records, validate_preference_batch,
)
from arabic_llm.tensor_batch import load_frozen_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class PreferenceDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_preference_splits(ROOT)
        cls.train = cls.data.splits["train"]
        cls.val = cls.data.splits["val"]
        cls.prior = load_instruction_splits(ROOT)
        cls.tok = load_frozen_tokenizer()

    def copy_splits(self):
        return {k: list(v) for k, v in self.data.splits.items()}

    def test_frozen_sizes_fingerprints_and_groups_without_tokenization(self):
        with patch("arabic_llm.preference_data.encode_chat", side_effect=AssertionError("encode during load")):
            d = load_preference_splits(ROOT)
        self.assertEqual({k: len(v) for k,v in d.splits.items()},
                         {"train":24, "val":8, "test":8})
        self.assertEqual(d.fingerprint, self.data.fingerprint)
        self.assertEqual(d.manifest["validation"]["groups"], 20)
        self.assertEqual(d.manifest["validation"]["normalized_user_prompt_overlap"], 0)
        self.assertFalse(d.manifest["validation"]["semantic_independence_proven"])

    def test_record_schema(self):
        r = self.train[0]
        self.assertEqual(PreferenceRecord.from_dict(r.to_dict()), r)
        for change in (
            {"extra": 1}, {"chosen": " "}, {"chosen": r.rejected},
            {"language":"xx"}, {"prompt":[{"role":"assistant","content":"Hi"}]},
            {"prompt":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hi"},
                       {"role":"user","content":"Next?"}]}, {"rejected":"x\x00y"},
            {"chosen":"\ud800"}, {"prompt":[{"role":"user","content":" hi "}]},
        ):
            with self.subTest(change=repr(change)), self.assertRaises((ValueError, TypeError)):
                PreferenceRecord.from_dict(r.to_dict() | change)

    def test_duplicate_json_key_and_nonstandard_constants(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/"x.jsonl"
            for raw in (b'{"chosen":"1","chosen":"2"}\n', b'{"chosen":NaN}\n',b'\n'):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_preference_jsonl(p)

    def test_group_leakage_and_id_leakage(self):
        for key in ("id","group_id"):
            s = self.copy_splits()
            s["val"][0] = replace(s["val"][0], **{key:getattr(s["train"][0],key)})
            with self.assertRaises(ValueError):
                validate_preference_splits(s, prior=self.prior)

    def test_normalized_duplicate_prompt_with_different_system(self):
        s = self.copy_splits()
        en = s["train"][1]
        user = en.prompt[-1].content.upper().replace(" ","  ")
        s["val"][1] = replace(s["val"][1], prompt=(Message("system","Be brief."), Message("user", user)))
        with self.assertRaises(ValueError):
            validate_preference_splits(s, prior=self.prior)

    def test_ch24_prompt_overlap(self):
        s = self.copy_splits()
        old = self.prior.splits["train"][0].messages[0].content
        s["train"][0] = replace(s["train"][0], prompt=(Message("user", old),))
        with self.assertRaisesRegex(ValueError, "CH24"):
            validate_preference_splits(s, prior=self.prior)

    def test_corrupted_frozen_manifest_and_file_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            shutil.copytree(ROOT/"data/ch26", root/"data/ch26")
            p = root/"data/ch26/manifest.json"
            original = p.read_bytes()
            p.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                load_preference_splits(root)
            p.write_bytes(original)
            p = root/"data/ch26/test.jsonl"
            p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "test file hash"):
                load_preference_splits(root)

    def test_both_branches_shape_prefix_masks_and_shift_on_train_val(self):
        for rows in (self.train, self.val):  # no tokenizing of the test split.
            for i in range(0,len(rows),4):
                part = rows[i:i+4]
                b = collate_preference_records(part,self.tok,max_context=128)
                self.assertEqual(b.record_ids, tuple(r.id for r in part))
                self.assertEqual(b.pair_count, len(part))
                for j,r in enumerate(part):
                    prefix=encode_prompt(self.tok,r.prompt,max_tokens=128).ids
                    for branch in (b.chosen,b.rejected):
                        n=len(branch.encodings[j].ids)-1
                        self.assertEqual(branch.encodings[j].ids[:len(prefix)],prefix)
                        self.assertEqual(branch.input_ids[j,:n].tolist(),list(branch.encodings[j].ids[:-1]))
                        self.assertEqual(branch.target_ids[j,:n].tolist(),list(branch.encodings[j].ids[1:]))
                        self.assertEqual(branch.target_ids[j,n-1].item(),self.tok.EOS_ID)
                        positions=branch.assistant_candidate_mask[j].nonzero().flatten().tolist()
                        self.assertEqual(positions,list(range(len(prefix)-1,n)))

    def test_reordered_or_flipped_valid_branch_rejected(self):
        part=self.train[:2]
        b=collate_preference_records(part,self.tok,max_context=128)
        other=collate_preference_records(tuple(reversed(part)),self.tok,max_context=128)
        for wrong in (replace(b,chosen=b.rejected),replace(b,rejected=other.rejected),
                      replace(b,record_ids=tuple(reversed(b.record_ids)))):
            with self.assertRaises(ValueError):
                validate_preference_batch(wrong)

    def test_no_truncation_and_duplicate_rows(self):
        with self.assertRaises(ValueError):
            collate_preference_records(self.train[:1],self.tok,max_context=8)
        with self.assertRaises(ValueError):
            collate_preference_records((self.train[0],self.train[0]),self.tok,max_context=128)

    def test_to_and_mask_tamper(self):
        b=collate_preference_records(self.train[:3],self.tok,max_context=128)
        moved=b.to("cpu")
        self.assertTrue(torch.equal(moved.chosen.target_ids,b.chosen.target_ids))
        mask=b.chosen.assistant_candidate_mask.clone()
        mask[0,0]=True
        with self.assertRaises(ValueError):
            validate_preference_batch(replace(b,chosen=replace(b.chosen,assistant_candidate_mask=mask)))


if __name__ == "__main__":
    unittest.main()
