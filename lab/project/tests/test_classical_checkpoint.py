"""Tests of saving the CH11 weights and the soundness of loading them."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import torch

from arabic_llm.classical_checkpoint import (
    save_classical_checkpoint, load_classical_checkpoint, MANIFEST_FILE,
    WEIGHTS_FILE, MAX_MANIFEST_BYTES,
)
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM


class ClassicalCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.cfg = ClassicalConfig(vocab_size=12, max_context=8, embedding_dim=8,
                                   num_heads=2, hidden_dim=16, num_layers=2,
                                   pad_id=9)
        self.model = ClassicalDecoderLM(self.cfg)
        self.token = "a" * 64
        self.training = "b" * 64
        self.ids = torch.tensor([[10, 3, 5], [10, 2, 9]])
        self.manifest = self.save()

    def save(self, **kwargs):
        arguments = dict(tokenizer_sha256=self.token,
                         training_config_sha256=self.training,
                         epoch=3, optimizer_steps=15)
        arguments.update(kwargs)
        return save_classical_checkpoint(self.model, self.path, **arguments)

    def load(self, **kwargs):
        arguments = dict(expected_tokenizer_sha256=self.token,
                         expected_training_config_sha256=self.training)
        arguments.update(kwargs)
        return load_classical_checkpoint(self.path, **arguments)

    def update_manifest(self, update):
        m = copy.deepcopy(self.manifest)
        update(m)
        (self.path / MANIFEST_FILE).write_text(json.dumps(m), encoding="utf-8")

    def test_roundtrip_exact_logits_and_all_params(self):
        # we change the weights with a real learning step before the full round.
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        self.model(self.ids).square().mean().backward()
        optimizer.step()
        m = self.save()
        loaded, restored = self.load()
        self.assertEqual(m, restored)
        self.assertEqual(self.cfg, loaded.config)
        self.assertFalse(loaded.training)
        self.assertTrue(torch.equal(self.model(self.ids), loaded(self.ids)))
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.equal(p, dict(loaded.named_parameters())[name]))
        self.assertEqual(m["kind"], "inference_weights_only")
        self.assertEqual(m["weights_bytes"], 4*self.cfg.expected_parameter_count)

    def test_format_little_endian_layout(self):
        raw = (self.path / WEIGHTS_FILE).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), self.manifest["weights_sha256"])
        offset = 0
        names = []
        params = dict(self.model.named_parameters())
        for spec in self.manifest["parameters"]:
            self.assertEqual(spec["offset_bytes"], offset)
            names.append(spec["name"])
            p = params[spec["name"]].detach().flatten()
            values = struct.unpack_from(f"<{p.numel()}f", raw, offset)
            self.assertTrue(torch.equal(torch.tensor(values), p))
            offset += spec["nbytes"]
        self.assertEqual(offset, len(raw))
        self.assertEqual(names, sorted(params))

    def test_repeat_identical_files_and_no_rng_side_effect(self):
        manifest0 = (self.path / MANIFEST_FILE).read_bytes()
        weights0 = (self.path / WEIGHTS_FILE).read_bytes()
        rng = torch.get_rng_state().clone()
        self.save()
        self.load()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(manifest0, (self.path / MANIFEST_FILE).read_bytes())
        self.assertEqual(weights0, (self.path / WEIGHTS_FILE).read_bytes())
        self.assertEqual({p.name for p in self.path.iterdir()},
                         {MANIFEST_FILE, WEIGHTS_FILE})

    def test_optional_config_hash(self):
        _, restored = self.load(expected_training_config_sha256=None)
        self.assertEqual(restored["training_config_sha256"], self.training)

    def test_wrong_tokenizer_and_training_config(self):
        for key in ("expected_tokenizer_sha256", "expected_training_config_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(**{key: "d" * 64})

    def test_wrong_digest_syntax(self):
        for d in ("x"*64, "A"*64, "abc", None):
            with self.subTest(d=d), self.assertRaises(ValueError):
                self.save(tokenizer_sha256=d)

    def test_bad_counters(self):
        for val in (-1, True, 3.5, 2**63):
            with self.subTest(val=val), self.assertRaises(ValueError):
                self.save(epoch=val)

    def test_corrupt_weights_hash(self):
        p = self.path / WEIGHTS_FILE
        b = bytearray(p.read_bytes())
        b[42] ^= 1
        p.write_bytes(b)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()

    def test_short_weights(self):
        p = self.path / WEIGHTS_FILE
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "byte length"):
            self.load()

    def test_long_weights(self):
        p = self.path / WEIGHTS_FILE
        p.write_bytes(p.read_bytes() + b"\0")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.load()

    def test_nonfinite_weights_even_hash_rewritten(self):
        p = self.path / WEIGHTS_FILE
        b = struct.pack("<f", float("nan")) + p.read_bytes()[4:]
        p.write_bytes(b)
        self.update_manifest(lambda m: m.update(weights_sha256=sha256(b).hexdigest()))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.load()

    def test_extra_manifest_field(self):
        self.update_manifest(lambda m: m.update(optimizer_state={}))
        with self.assertRaises(ValueError):
            self.load()

    def test_duplicate_manifest_key(self):
        p = self.path / MANIFEST_FILE
        raw = p.read_text()
        p.write_text('{"version":1,' + raw.lstrip()[1:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_manifest_size_bound(self):
        (self.path / MANIFEST_FILE).write_bytes(b" " * (MAX_MANIFEST_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.load()

    def test_no_path_redirection(self):
        self.update_manifest(lambda m: m.update(weights_file="../outside"))
        with self.assertRaises(ValueError):
            self.load()

    def test_no_bool_version(self):
        self.update_manifest(lambda m: m.update(version=True))
        with self.assertRaises(ValueError):
            self.load()

    def test_malformed_layout(self):
        changes = [
            lambda m: m["parameters"][0].update(offset_bytes=4),
            lambda m: m["parameters"][0].update(nbytes=1),
            lambda m: m["parameters"][0].update(name="fake"),
            lambda m: m["parameters"][0].update(shape=[1]),
            lambda m: m["parameters"].reverse(),
            lambda m: m["parameters"].pop(),
        ]
        for change in changes:
            with self.subTest(change=change):
                self.update_manifest(change)
                with self.assertRaises(ValueError):
                    self.load()

    def test_model_config_bounds(self):
        self.update_manifest(lambda m: m["model_config"].update(max_context=10**8))
        with self.assertRaisesRegex(ValueError, "limits"):
            self.load()

    def test_wrong_model_dtype(self):
        self.model.double()
        with self.assertRaisesRegex(ValueError, "FP32"):
            self.save()

    def test_save_nonfinite_model(self):
        with torch.no_grad():
            self.model.lm_head_weight[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.save()

    def test_symlink_weights_rejected(self):
        p = self.path / WEIGHTS_FILE
        target = self.path / "alt.f32"
        p.rename(target)
        try:
            p.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are unavailable on this platform")
        with self.assertRaisesRegex(ValueError, "nonsymlink"):
            self.load()


if __name__ == "__main__":
    unittest.main()
