import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import torch

from arabic_llm.bigram import BigramLM
from arabic_llm.bigram_checkpoint import (
    save_bigram_checkpoint, load_bigram_checkpoint, WEIGHTS_FILE, MANIFEST_FILE,
)

TOK = "a" * 64
EXP = "b" * 64


class BigramCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = BigramLM(4)
        with torch.no_grad():
            self.model.weight.copy_(torch.arange(16, dtype=torch.float32).view(4, 4) / 3)
        self.meta = save_bigram_checkpoint(self.model, self.root,
                     tokenizer_sha256=TOK, experiment_sha256=EXP)

    def load(self, **overrides):
        options = dict(expected_vocab_size=4, expected_tokenizer_sha256=TOK,
                       expected_experiment_sha256=EXP)
        options.update(overrides)
        return load_bigram_checkpoint(self.root, **options)

    def modify_manifest(self, **replacements):
        (self.root / MANIFEST_FILE).write_text(json.dumps({**self.meta, **replacements}))

    def test_round_trip_exact(self):
        recovered = self.load()
        self.assertTrue(torch.equal(self.model.weight, recovered.weight))
        self.assertTrue(torch.equal(self.model(torch.tensor([[0, 3]])),
                                    recovered(torch.tensor([[0, 3]]))))
        self.assertEqual(len((self.root / WEIGHTS_FILE).read_bytes()), 64)
        self.assertEqual(struct.unpack("<f", (self.root / WEIGHTS_FILE).read_bytes()[:4])[0], 0.0)

    def test_wrong_vocab(self):
        with self.assertRaises(ValueError):
            self.load(expected_vocab_size=5)

    def test_wrong_tokenizer(self):
        with self.assertRaises(ValueError):
            self.load(expected_tokenizer_sha256="c" * 64)

    def test_wrong_experiment(self):
        with self.assertRaises(ValueError):
            self.load(expected_experiment_sha256="c" * 64)

    def test_corrupt_weights(self):
        p = self.root / WEIGHTS_FILE
        data = p.read_bytes()
        p.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()

    def test_truncated_weights(self):
        p = self.root / WEIGHTS_FILE
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "length"):
            self.load()

    def test_nonfinite_even_matching_sha(self):
        p = self.root / WEIGHTS_FILE
        raw = struct.pack("<f", float("nan")) + p.read_bytes()[4:]
        p.write_bytes(raw)
        self.modify_manifest(weights_sha256=hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.load()

    def test_path_injection_ignored_by_schema(self):
        self.modify_manifest(weights_file="../other")
        with self.assertRaises(ValueError):
            self.load()

    def test_invalid_fields(self):
        self.modify_manifest(extra="unexpected")
        with self.assertRaises(ValueError):
            self.load()

    def test_duplicate_keys(self):
        p = self.root / MANIFEST_FILE
        p.write_text(p.read_text().replace('"version": 1', '"version": 1, "version": 1'))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_save_nonfinite(self):
        with torch.no_grad():
            self.model.weight[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            save_bigram_checkpoint(self.model, self.root, tokenizer_sha256=TOK,
                                   experiment_sha256=EXP)


if __name__ == "__main__":
    unittest.main()
