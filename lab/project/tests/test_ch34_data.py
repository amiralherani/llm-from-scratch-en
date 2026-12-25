"""Independent tests of the CH34 evaluation contract and of contamination failure before generation."""
from dataclasses import replace
from pathlib import Path
import json
import shutil
import tempfile
import unittest

from arabic_llm.chat_template import encode_prompt
from arabic_llm.evaluation_data import (
    EvaluationData, MANIFEST_SHA256, TaskRecord, TextRecord,
    _read_jsonl, _validate_groups, audit_contamination,
    load_evaluation_data, trigram_jaccard,
)
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


class CH34DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_evaluation_data(ROOT)

    def test_manifest_counts_audit(self):
        data = self.data
        self.assertIsInstance(data, EvaluationData)
        self.assertEqual(data.manifest_sha256, MANIFEST_SHA256)
        self.assertEqual((len(data.tasks), len(data.texts)), (24, 8))
        self.assertEqual((len({r.group_id for r in data.tasks}), len({r.group_id for r in data.texts})), (12, 4))
        self.assertEqual(data.audit["status"], "PASS")
        self.assertEqual(data.audit["prior_files"], 16)
        self.assertEqual(data.audit["prior_source_units"], 436)
        self.assertEqual(data.audit["prior_comparisons"], 13952)
        self.assertEqual(data.audit["heldout_other_group_comparisons"], 480)
        self.assertFalse(data.audit["exact_hits"])
        self.assertFalse(data.audit["near_hits"])

    def test_round_trip_record_schema(self):
        for r in self.data.tasks:
            self.assertEqual(TaskRecord.from_dict(r.to_dict()), r)
            self.assertEqual(tuple(m.role for m in r.messages), ("system", "user"))
            self.assertEqual(r.messages[1].content, r.prompt)
        for r in self.data.texts:
            self.assertEqual(TextRecord.from_dict(r.to_dict()), r)

    def test_prompt_context_reserve_and_text_content_lengths(self):
        tokenizer = ByteBPETokenizer.load(ROOT / "artifacts/tokenizer_ch02.json")
        lengths = [len(encode_prompt(tokenizer, r.messages, max_tokens=112).ids) for r in self.data.tasks]
        self.assertEqual((min(lengths), max(lengths)), (67, 93))
        lengths = [len(tokenizer.encode(r.text, add_bos=False, add_eos=False)) for r in self.data.texts]
        self.assertEqual((min(lengths), max(lengths)), (55, 81))

    def test_reject_unknown_field(self):
        with self.assertRaises(ValueError):
            TaskRecord.from_dict(self.data.tasks[0].to_dict() | {"extra": False})
        with self.assertRaises(ValueError):
            TextRecord.from_dict(self.data.texts[0].to_dict() | {"extra": 2})

    def test_reject_bad_language_id(self):
        with self.assertRaises(ValueError):
            replace(self.data.tasks[0], language="fr")
        with self.assertRaises(ValueError):
            replace(self.data.texts[0], id="elsewhere")

    def test_reject_bad_answer_kind(self):
        r = self.data.tasks[0]
        for value in ("04", "+4", "-0", "\u0664", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(r, expected=value)
        with self.assertRaises(ValueError):
            replace(r, answer_kind="choice", expected="A")

    def test_reject_choice_wrong_order(self):
        r = next(r for r in self.data.tasks if r.answer_kind == "choice")
        for value in ("A: one A: again B: two", "B: two A: one", "A: one"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(r, prompt=value)
        with self.assertRaises(ValueError):
            replace(r, expected="C")

    def test_reject_duplicate_id_or_bilingual_answer_mismatch(self):
        rows = self.data.tasks
        with self.assertRaises(ValueError):
            _validate_groups((rows[0], rows[0], *rows[2:]), self.data.texts)
        with self.assertRaises(ValueError):
            _validate_groups((replace(rows[0], expected="45"), *rows[1:]), self.data.texts)

    def test_reject_noncanonical_jsonl(self):
        for raw in (b'', b'{}', b'{}\n\n', b'{"a":1,"a":2}\n', b'{"a":NaN}\n'):
            with self.subTest(raw=raw), self.assertRaises((ValueError, UnicodeError)):
                _read_jsonl(raw)

    def test_near_normalization(self):
        self.assertEqual(trigram_jaccard("\u0627\u064e\u0644\u0646\u0651\u064e\u0635\u0651\u060c \u0627\u0644\u062c\u0645\u064a\u0644!", "\u0627\u0644\u0646\u0635 \u0627\u0644\u062c\u0645\u064a\u0644"), 1.0)
        self.assertEqual(trigram_jaccard("HELLO   world!", "hello world"), 1.0)
        self.assertEqual(trigram_jaccard("abc", "xyz"), 0.0)
        self.assertEqual(trigram_jaccard("", ""), 0.0)

    def test_detect_normalized_exact_and_near(self):
        r = self.data.tasks[1]
        raw = json.dumps({"id": "example", "messages": [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": r.prompt.upper()},
            {"role": "assistant", "content": "unused"}
        ]}, ensure_ascii=False).encode("utf-8") + b"\n"
        audit = audit_contamination((r,), (), {"prior": raw})
        self.assertEqual(audit["status"], "FAIL")
        self.assertEqual(len(audit["exact_hits"]), 1)
        self.assertEqual(len(audit["near_hits"]), 1)
        self.assertEqual(audit["max_prior_trigram_jaccard"], 1.0)

    def test_detect_intraheldout_other_group(self):
        r, other = self.data.tasks[0], self.data.tasks[2]
        duplicated = replace(other, prompt=r.prompt)
        raw = b'{"id":"prior","text":"unrelated English content"}\n'
        audit = audit_contamination((r, duplicated), (), {"prior": raw})
        self.assertEqual(audit["status"], "FAIL")
        self.assertEqual(audit["exact_hits"][0]["source"], "heldout_other_group")

    def test_do_not_compare_prior_system_assistant(self):
        r = self.data.tasks[0]
        raw = json.dumps({"id": "prior", "messages": [
            {"role": "system", "content": r.prompt},
            {"role": "user", "content": "Unrelated English content"},
            {"role": "assistant", "content": r.prompt}
        ]}, ensure_ascii=False).encode("utf-8") + b"\n"
        audit = audit_contamination((r,), (), {"prior": raw})
        self.assertEqual(audit["prior_source_units"], 1)
        self.assertEqual(audit["status"], "PASS")

    def test_detect_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "data", root / "data")
            file = root / "data/ch34/manifest.json"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                load_evaluation_data(root)

    def test_detect_task_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "data", root / "data")
            file = root / "data/ch34/tasks.jsonl"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "data SHA-256"):
                load_evaluation_data(root)

    def test_detect_prior_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "data", root / "data")
            file = root / "data/ch27/train.jsonl"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "data SHA-256"):
                load_evaluation_data(root)

    def test_detect_prior_source_inventory_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "data", root / "data")
            (root / "data/ch27/new.jsonl").write_bytes(b'{}\n')
            with self.assertRaisesRegex(ValueError, "source inventory"):
                load_evaluation_data(root)

    def test_future_chapter_data_does_not_redefine_prior_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "data", root / "data")
            # CH35 now really exists; the test of the later files stays isolated.
            (root / "data/ch35").mkdir(exist_ok=True)
            (root / "data/ch35/future.jsonl").write_bytes(b'{}\n')
            self.assertEqual(load_evaluation_data(root).audit, self.data.audit)


if __name__ == "__main__":
    unittest.main()
