"""Tests of the instruction contract: no training and no evaluation of language quality."""
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from arabic_llm.chat_template import Message, decode_chat, encode_chat
from arabic_llm.instruction_data import (
    InstructionRecord, load_instruction_splits, read_instruction_jsonl,
    validate_instruction_splits, normalize_request, PretrainMetadata,
    MANIFEST_SHA256, pretrain_metadata, split_fingerprint,
)
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def rec(split, language, *, group=None, user=None, answer="2"):
    return InstructionRecord(
        f"{split}-{language}", group or f"group-{split}", language,
        (Message("user", user or f"query-{split}-{language}"), Message("assistant", answer)),
        "authored-test-fixture", "test fixture",
    )


def fixture():
    return {s: (rec(s, "ar"), rec(s, "en")) for s in ("train", "val", "test")}


class InstructionDataTests(unittest.TestCase):
    def test_frozen_and_roundtrip(self):
        data = load_instruction_splits(ROOT)
        repeat = load_instruction_splits(ROOT)
        self.assertEqual(data.fingerprint, repeat.fingerprint)
        self.assertEqual(dict(data.split_fingerprints), dict(repeat.split_fingerprints))
        self.assertEqual(
            {s: len(rs) for s, rs in data.splits.items()}, {"train": 28, "val": 6, "test": 6}
        )
        self.assertEqual(data.manifest["validation"]["groups"], 20)
        self.assertEqual(hashlib.sha256((ROOT/"data/ch24/manifest.json").read_bytes()).hexdigest(),
                         MANIFEST_SHA256)
        tokenizer = ByteBPETokenizer.load(ROOT/"artifacts/tokenizer_ch02.json")
        for rows in data.splits.values():
            for row in rows:
                enc = encode_chat(tokenizer, row.messages, max_tokens=128)
                self.assertLessEqual(len(enc.ids), 128)
                self.assertEqual(decode_chat(tokenizer, enc.ids, max_tokens=128), row.messages)
                self.assertEqual(InstructionRecord.from_dict(row.to_dict()), row)

    def test_valid_explicit_groups(self):
        self.assertEqual(validate_instruction_splits(fixture())["groups"], 3)

    def test_exact_duplicate_identity(self):
        f = fixture()
        f["val"] = (dataclasses.replace(f["val"][0], id=f["train"][0].id), f["val"][1])
        with self.assertRaisesRegex(ValueError, "duplicate instruction id"):
            validate_instruction_splits(f)

    def test_group_cross_split(self):
        f = fixture()
        f["val"] = tuple(dataclasses.replace(r, group_id=f["train"][0].group_id) for r in f["val"])
        with self.assertRaisesRegex(ValueError, "group leakage"):
            validate_instruction_splits(f)

    def test_exact_conversation_duplicate_within_split(self):
        f = fixture()
        f["train"] = (
            f["train"][0],
            dataclasses.replace(f["train"][1], messages=f["train"][0].messages),
        )
        with self.assertRaisesRegex(ValueError, "exact duplicate conversation"):
            validate_instruction_splits(f)

    def test_normalized_request_overlap(self):
        f = fixture()
        f["train"] = (rec("train", "ar", user="ＦＯＯ\t Bar"), f["train"][1])
        f["test"] = (rec("test", "ar", user="foo   BAR", answer="other"), f["test"][1])
        self.assertEqual(normalize_request("ＦＯＯ\t Bar"), "foo bar")
        with self.assertRaisesRegex(ValueError, "normalized user request leakage"):
            validate_instruction_splits(f)

    def test_second_request_overlap_detected(self):
        f = fixture()
        r = f["val"][0]
        f["val"] = (dataclasses.replace(r, messages=(
            *r.messages, Message("user", f["train"][1].messages[0].content), Message("assistant", "x")
        )), f["val"][1])
        with self.assertRaisesRegex(ValueError, "normalized user request leakage"):
            validate_instruction_splits(f)

    def test_group_must_be_bilingual(self):
        f = fixture()
        f["test"] = (f["test"][0], dataclasses.replace(f["test"][1], group_id="unpaired"))
        with self.assertRaisesRegex(ValueError, "group must contain"):
            validate_instruction_splits(f)

    def test_missing_split_or_empty(self):
        f = fixture()
        del f["test"]
        with self.assertRaisesRegex(ValueError, "train/val/test"):
            validate_instruction_splits(f)
        f = fixture()
        f["test"] = ()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            validate_instruction_splits(f)

    def test_pretrain_id_and_group_collision(self):
        f = fixture()
        metadata = PretrainMetadata(frozenset({f["train"][0].id}), frozenset(), frozenset(), "sha")
        with self.assertRaisesRegex(ValueError, "collides with pretrain"):
            validate_instruction_splits(f, pretrain_metadata=metadata)
        metadata = PretrainMetadata(frozenset(), frozenset({f["train"][0].group_id}), frozenset(), "sha")
        with self.assertRaisesRegex(ValueError, "collides with pretrain"):
            validate_instruction_splits(f, pretrain_metadata=metadata)

    def test_pretrain_content_collision(self):
        f = fixture()
        text_hash = hashlib.sha256(normalize_request(f["val"][0].messages[0].content).encode()).hexdigest()
        meta = PretrainMetadata(frozenset(), frozenset(), frozenset({text_hash}), "sha")
        with self.assertRaisesRegex(ValueError, "equals complete pretrain document"):
            validate_instruction_splits(f, pretrain_metadata=meta)

    def test_pretrain_hash_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corpus.jsonl"
            p.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pretrain corpus hash mismatch"):
                pretrain_metadata(p)

    def test_strict_record_fields(self):
        obj = rec("train", "ar").to_dict()
        obj["unknown"] = 1
        with self.assertRaisesRegex(ValueError, "exact record schema"):
            InstructionRecord.from_dict(obj)
        del obj["unknown"]
        obj["messages"][0]["role2"] = "user"
        with self.assertRaisesRegex(ValueError, "message fields"):
            InstructionRecord.from_dict(obj)

    def test_invalid_metadata(self):
        r = rec("train", "ar")
        for fields in ({"id": " x"}, {"language": "mixed"}, {"license": ""}, {"provenance": "a\x00b"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                dataclasses.replace(r, **fields)

    def test_invalid_roles_and_unicode_and_empty(self):
        r = rec("train", "ar")
        with self.assertRaises((ValueError, TypeError)):
            dataclasses.replace(r, messages=(Message("user", "q"),))
        with self.assertRaises((ValueError, TypeError)):
            dataclasses.replace(r, messages=(Message("user", "q"), Message("assistant", " ")))
        with self.assertRaises((ValueError, TypeError)):
            dataclasses.replace(r, messages=(Message("user", "\ud800"), Message("assistant", "a")))

    def test_read_duplicate_keys_and_blank_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.jsonl"
            raw = json.dumps(rec("train","ar").to_dict(), ensure_ascii=False)
            for content in (raw[:-1]+',"id":"dup"}\n', raw+"\n\n", raw.replace('"train-ar"', "NaN", 1)+"\n"):
                p.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_instruction_jsonl(p)

    def test_unicode_line_separator_inside_json_not_a_record_boundary(self):
        r = rec("test", "en", user="first\u2028second")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.jsonl"
            p.write_text(json.dumps(r.to_dict(), ensure_ascii=False)+"\n", encoding="utf-8")
            self.assertEqual(read_instruction_jsonl(p), (r,))

    def test_manifest_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root/"data/ch24"
            d.mkdir(parents=True)
            (d/"manifest.json").write_bytes((ROOT/"data/ch24/manifest.json").read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                load_instruction_splits(root)

    def test_split_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT/"data/ch24", root/"data/ch24")
            f = root/"data/ch24/train.jsonl"
            f.write_bytes(f.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "train file hash mismatch"):
                load_instruction_splits(root)

    def test_split_fingerprint_order_sensitive(self):
        rows = fixture()["train"]
        self.assertNotEqual(split_fingerprint(rows), split_fingerprint(rows[::-1]))


if __name__ == "__main__":
    unittest.main()
