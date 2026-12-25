import shutil
import tempfile
import unittest
from pathlib import Path

from arabic_llm.data_contract import (
    DEFAULT_ROOT, load_frozen_data, split_stats, iter_document_batches,
)
from arabic_llm.corpus import Document
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tensor_batch import validate_batch


class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_frozen_data()

    def test_counts_and_split_disjointness(self):
        d = self.data
        self.assertEqual({k: len(v) for k, v in d.splits.items()},
                         {"train": 116, "val": 14, "test": 14})
        groups = [set(x.group_id for x in docs) for docs in d.splits.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(d.tokenizer.vocab_size, 768)
        self.assertEqual(len(d.hashes), 6)

    def test_frozen_mapping(self):
        with self.assertRaises(TypeError):
            self.data.splits["train"] = ()

    def test_exact_token_statistics(self):
        expected = {"train": (116, 82, 127, 11522),
                    "val": (14, 94, 115, 1452), "test": (14, 89, 128, 1467)}
        for name, docs in self.data.splits.items():
            s = split_stats(self.data.tokenizer, docs, context_length=128)
            self.assertEqual((s["documents"], s["min_targets"], s["max_targets"],
                              s["target_tokens"]), expected[name])
            self.assertEqual(s["target_tokens"] - s["content_tokens"], len(docs))
            self.assertEqual(s["over_context_ids"], [])

    def test_test_split_includes_boundary(self):
        s = split_stats(self.data.tokenizer, self.data.splits["test"], context_length=127)
        self.assertGreater(len(s["over_context_ids"]), 0)

    def test_real_batches(self):
        d = self.data
        for name, docs in d.splits.items():
            batches = list(iter_document_batches(d.tokenizer, docs, batch_size=4, max_context=128))
            actual = 0
            offset = 0
            for batch in batches:
                validate_batch(batch, max_context=128)
                actual += int(batch.valid_mask.sum().item())
                for ids, mask, labels in zip(batch.input_ids, batch.valid_mask, batch.labels):
                    original = docs[offset]
                    self.assertEqual(ids[mask].tolist(), [ByteBPETokenizer.BOS_ID, *d.tokenizer.encode(original.text)])
                    self.assertEqual(labels[mask].tolist(), [*d.tokenizer.encode(original.text), ByteBPETokenizer.EOS_ID])
                    offset += 1
            self.assertEqual(offset, len(docs))
            self.assertEqual(actual, split_stats(d.tokenizer, docs, context_length=128)["target_tokens"])

    def test_overlength_rejected_before_first_batch(self):
        d = self.data
        short = Document("short", "a", "en", "own", "CC0", "g1")
        long = Document("long", "x" * 1000, "en", "own", "CC0", "g2")
        it = iter_document_batches(d.tokenizer, [short, long], batch_size=1, max_context=4)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            next(it)

    def test_invalid_batch_size(self):
        for value in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                next(iter_document_batches(self.data.tokenizer, self.data.splits["train"],
                                           batch_size=value, max_context=128))

    def test_invalid_context(self):
        for value in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                split_stats(self.data.tokenizer, self.data.splits["train"], context_length=value)

    def test_duplicate_document_rejected(self):
        one = self.data.splits["train"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            split_stats(self.data.tokenizer, [one, one], context_length=128)

    def test_contract_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "configs/data/ch04.json"
            p.parent.mkdir(parents=True)
            p.write_bytes((DEFAULT_ROOT / "configs/data/ch04.json").read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "contract SHA-256"):
                load_frozen_data(root)

    def test_artifact_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(DEFAULT_ROOT / "configs/data", root / "configs/data")
            shutil.copytree(DEFAULT_ROOT / "data/ch02", root / "data/ch02")
            shutil.copytree(DEFAULT_ROOT / "artifacts", root / "artifacts")
            p = root / "data/ch02/prepared/val.jsonl"
            p.write_bytes(p.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "val.jsonl"):
                load_frozen_data(root)


if __name__ == "__main__":
    unittest.main()
