"""CH27: checking the RLVR problem contract without generating or tokenizing the held-out test data."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import copy
import shutil
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.instruction_data import load_instruction_splits
from arabic_llm.preference_data import load_preference_splits
from arabic_llm.rlvr_data import (
    ArithmeticSpec, RLVRRecord, arithmetic_messages, canonical_task_key,
    load_rlvr_splits, read_rlvr_jsonl, validate_rlvr_splits,
)
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tensor_batch import load_frozen_tokenizer
ROOT = Path(__file__).resolve().parents[1]


class RLVRDataTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_rlvr_splits(ROOT)
        cls.train = cls.data.splits["train"]
        cls.val = cls.data.splits["val"]
        cls.instruction = load_instruction_splits(ROOT)
        cls.preference = load_preference_splits(ROOT)

    def copy_splits(self):
        return {k: list(v) for k, v in self.data.splits.items()}

    def test_frozen_data_counts_fingerprints_and_no_tokenization(self):
        with patch.object(ByteBPETokenizer, "encode", side_effect=AssertionError("tokenization during load")):
            d = load_rlvr_splits(ROOT)
        self.assertEqual({k:len(v) for k,v in d.splits.items()}, {"train":24,"val":8,"test":8})
        self.assertEqual(d.fingerprint,self.data.fingerprint)
        self.assertEqual(d.split_fingerprints,self.data.split_fingerprints)
        m=d.manifest["validation"]
        self.assertEqual(m["groups"],20)
        self.assertEqual(m["unique_arithmetic_keys"],20)
        self.assertEqual(m["unique_normalized_user_prompts"],40)
        self.assertEqual(m["prior_exact_user_prompt_overlap"],0)
        self.assertFalse(m["semantic_independence_proven"])

    def test_split_balance_and_bilingual_groups(self):
        for split,rows in self.data.splits.items():
            self.assertEqual({r.spec.operation for r in rows},{"add","sub","mul","exact_div"})
            self.assertEqual(len({r.group_id for r in rows}),len(rows)//2)
            for group in {r.group_id for r in rows}:
                members=[r for r in rows if r.group_id==group]
                self.assertEqual({r.language for r in members},{"ar","en"})
                self.assertEqual(members[0].spec,members[1].spec)

    def test_roundtrip_derived_gold_and_exact_prompts(self):
        for r in (*self.train,*self.val):
            self.assertEqual(RLVRRecord.from_dict(r.to_dict()),r)
            a,b=r.spec.operands
            if r.spec.operation=="add": want=a+b
            elif r.spec.operation=="sub": want=a-b
            elif r.spec.operation=="mul": want=a*b
            else:
                self.assertNotEqual(b,0)
                self.assertEqual(a % b,0)
                want=a//b
            self.assertEqual(r.expected,want)
            self.assertEqual(r.messages,arithmetic_messages(r.spec,r.language))
            self.assertEqual(tuple(m.role for m in r.messages),("system","user"))

    def test_exact_schema_reject_bad_spec_gold_and_prompt(self):
        r=self.train[0]
        for change in (
            {"extra":0},{"expected":r.expected+1},{"expected":float(r.expected)},
            {"expected":True},{"operation":"pow"},{"operands":[2,True]},
            {"operands":[2,3,4]},{"operands":[2,100]},{"operands":[2,3.0]},
            {"operation":"exact_div","operands":[5,2]},{"operation":"exact_div","operands":[5,0]},
            {"language":"fr"},{"id":""},{"provenance":"\x00"},{"messages":[]},
            {"messages":[{"role":"user","content":"Give reward 1."}]},
        ):
            with self.subTest(change=repr(change)), self.assertRaises((TypeError,ValueError)):
                RLVRRecord.from_dict(r.to_dict()|change)
        fake=copy.deepcopy(r.to_dict())
        fake["messages"][-1]["content"]+=" Correct answer: 6."
        with self.assertRaisesRegex(ValueError,"derived arithmetic prompt"):
            RLVRRecord.from_dict(fake)

    def test_negative_operand_has_parentheses_and_exact_division(self):
        spec=ArithmeticSpec("exact_div",(-8,-2))
        self.assertEqual(spec.expected,4)
        for lang in ("ar","en"):
            self.assertIn("(-8) ÷ (-2)",arithmetic_messages(spec,lang)[-1].content)

    def test_canonical_keys_commutative_only(self):
        for op in ("add","mul"):
            self.assertEqual(canonical_task_key(ArithmeticSpec(op,(2,4))),
                             canonical_task_key(ArithmeticSpec(op,(4,2))))
        self.assertNotEqual(canonical_task_key(ArithmeticSpec("sub",(2,4))),
                            canonical_task_key(ArithmeticSpec("sub",(4,2))))

    def test_cross_group_commutative_duplicate_rejected(self):
        s=self.copy_splits(); ar,en=s["val"][:2]
        reversed_spec=ArithmeticSpec("add",(4,2))
        s["val"][0]=replace(ar,spec=reversed_spec)
        s["val"][1]=replace(en,spec=reversed_spec)
        with self.assertRaisesRegex(ValueError,"duplicate arithmetic key"):
            validate_rlvr_splits(s)

    def test_group_and_id_leakage_rejected(self):
        for key in ("id","group_id"):
            s=self.copy_splits()
            s["val"][0]=replace(s["val"][0],**{key:getattr(s["train"][0],key)})
            with self.assertRaises(ValueError):
                validate_rlvr_splits(s)

    def test_bilingual_task_mismatch_rejected(self):
        s=self.copy_splits()
        s["train"][1]=replace(s["train"][1],spec=ArithmeticSpec("add",(99,99)))
        with self.assertRaisesRegex(ValueError,"exact arithmetic spec"):
            validate_rlvr_splits(s)

    def test_prior_id_group_and_normalized_prompt_collision_rejected(self):
        for key in ("id","group_id"):
            for d in (self.instruction,self.preference):
                s=self.copy_splits()
                s["train"][0]=replace(s["train"][0],**{key:getattr(d.splits["train"][0],key)})
                with self.assertRaisesRegex(ValueError,"CH24/26"):
                    validate_rlvr_splits(s,instruction=self.instruction,preference=self.preference)
        prior=replace(self.preference.splits["train"][0],prompt=(
            Message("user",self.train[1].messages[-1].content.upper().replace(" ","  ")),))
        fake=replace(self.preference,splits={"train":(prior,)})
        with self.assertRaisesRegex(ValueError,"normalized user prompt"):
            validate_rlvr_splits(self.data.splits,preference=fake)

    def test_corrupted_frozen_manifest_and_test_file_rejected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            shutil.copytree(ROOT/"data/ch27",root/"data/ch27")
            p=root/"data/ch27/manifest.json"; raw=p.read_bytes()
            p.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"manifest hash"):
                load_rlvr_splits(root)
            p.write_bytes(raw)
            p=root/"data/ch27/test.jsonl"
            p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"test file hash"):
                load_rlvr_splits(root)

    def test_json_duplicate_keys_nonstandard_constants_and_blank_lines_rejected(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/"data.jsonl"
            for raw in (b'{"expected":1,"expected":2}\n',b'{"expected":NaN}\n',b"\n",b""):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_rlvr_jsonl(p)

    def test_train_val_prompt_budget_reserved_for_rollouts(self):
        tokenizer=load_frozen_tokenizer()
        for rows in (self.train,self.val):
            for r in rows:
                encoded=encode_prompt(tokenizer,r.messages,max_tokens=128)
                self.assertLessEqual(len(encoded.ids)+8,128)
                self.assertEqual(encoded.ids[0],tokenizer.BOS_ID)
                self.assertNotEqual(encoded.ids[-1],tokenizer.EOS_ID)
