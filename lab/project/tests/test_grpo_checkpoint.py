"""CH28: a test of the soundness of the chosen weights, not resuming an optimizer."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from arabic_llm.checkpoint_io import read_checkpoint, write_checkpoint
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.grpo_checkpoint import (GRPOBinding, load_grpo_checkpoint, save_grpo_checkpoint)
from arabic_llm.tokenizer import ByteBPETokenizer


class GRPOCheckpointTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tokenizer_path = self.root / "tokenizer.json"
        ByteBPETokenizer().save(self.tokenizer_path)
        digest = sha256(self.tokenizer_path.read_bytes()).hexdigest()
        self.config = ModelConfig(profile="grpo_checkpoint_test", vocab_size=259,
                                  context_length=32, d_model=8, n_layers=1,
                                  n_q_heads=2, n_kv_heads=1, head_dim=4,
                                  ffn_hidden_dim=16, binding_mode="frozen",
                                  tokenizer_sha256=digest)
        self.binding = GRPOBinding(self.config, digest, "1"*64, "2"*64, "3"*64,
                                  "4"*64, "5"*64, "bootstrap", "6"*64, "6"*64, 2, 3)
        self.model = PackedDecoderLM(self.config, seed=7)
        self.path = self.root / "selected.ckpt"

    def save(self):
        save_grpo_checkpoint(self.path, self.model, self.binding)

    def load(self, binding=None):
        return load_grpo_checkpoint(self.path, binding or self.binding,
                                   tokenizer_path=self.tokenizer_path)

    def test_roundtrip_exact_weights_new_model_and_logits(self):
        self.model.train()
        self.save()
        rng = torch.random.get_rng_state().clone()
        restored = self.load()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIsNot(restored, self.model)
        self.assertFalse(restored.training)
        self.assertTrue(self.model.training)
        for name, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, restored.state_dict()[name]), name)
        self.assertTrue(all(p.requires_grad and p.grad is None for p in restored.parameters()))
        self.assertIs(restored.lm_head_weight, restored.token_embedding.weight)
        self.assertEqual(model_digest(restored), model_digest(self.model))
        x = torch.tensor([[257, 100, 258]])
        args = dict(segment_ids=torch.zeros_like(x), position_ids=torch.arange(3)[None],
                    valid_mask=torch.ones_like(x, dtype=torch.bool))
        with torch.no_grad():
            self.assertTrue(torch.equal(self.model.eval()(x, **args), restored(x, **args)))

    def test_checkpoint_determinism_and_explicit_weights_only(self):
        self.save()
        first = self.path.read_bytes()
        self.save()
        self.assertEqual(self.path.read_bytes(), first)
        metadata, tensors = read_checkpoint(self.path)
        self.assertFalse(metadata["resumable"])
        self.assertEqual(metadata["kind"], "weights_only")
        self.assertEqual(metadata["binding"], self.binding.to_dict())
        self.assertEqual(metadata["model_sha256"], model_digest(self.model))
        self.assertEqual(set(tensors), {"model/"+n for n in self.model.state_dict()})
        self.assertEqual(GRPOBinding.from_dict(metadata["binding"]), self.binding)

    def test_every_lineage_field_bound(self):
        self.save()
        for changes in ({"template_sha256": "9"*64}, {"dataset_manifest_sha256": "9"*64},
                        {"dataset_fingerprint": "9"*64}, {"sft_checkpoint_sha256": "9"*64},
                        {"parent_model_sha256": "9"*64, "reference_model_sha256": "9"*64},
                        {"config_sha256": "9"*64}, {"stage": "grpo"},
                        {"successful_updates": 1}, {"attempted_updates": 4},
                        {"model_config": replace(self.config, profile="other")}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "lineage binding"):
                self.load(replace(self.binding, **changes))
        # the same token table but a different file; the link is built on the artifact's bytes.
        self.tokenizer_path.write_bytes(self.tokenizer_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "tokenizer SHA-256 mismatch"):
            self.load()

    def test_typed_binding(self):
        for key, value in (("successful_updates", True), ("successful_updates", -1),
                           ("successful_updates", 4), ("successful_updates", 0),
                           ("attempted_updates", 1), ("attempted_updates", 2.0),
                           ("stage", "other"), ("parent_model_sha256", "9"*64),
                           ("template_sha256", "xyz"), ("tokenizer_sha256", "9"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.binding, **{key: value})
        value = self.binding.to_dict()
        value["extra"] = "not allowed"
        with self.assertRaises(ValueError):
            GRPOBinding.from_dict(value)

    def test_reject_foreign_metadata_and_architecture(self):
        self.save()
        metadata, tensors = read_checkpoint(self.path)
        for key, value in (("format", "x"), ("version", True), ("kind", "resume"),
                           ("resumable", True), ("architecture", {"dtype": "float64"}),
                           ("optimizer", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                write_checkpoint(self.path, {**metadata, key: value}, tensors)
                self.load()

    def test_reject_weight_names_shapes_and_dtypes(self):
        self.save()
        metadata, original = read_checkpoint(self.path)
        key = next(iter(original))
        bad_states = [
            {k:v for k,v in original.items() if k != key},
            {**original, "optimizer/step": torch.tensor(1)},
            {**original, key: original[key].flatten()[:1]},
            {**original, key: original[key].to(torch.float64)},
        ]
        for state in bad_states:
            with self.subTest(keys=tuple(state), dtype=state.get(key, torch.empty(0)).dtype), self.assertRaises(ValueError):
                write_checkpoint(self.path, metadata, state)
                self.load()

    def test_reject_model_digest_after_repacking_valid_container(self):
        self.save()
        metadata, weights = read_checkpoint(self.path)
        key = next(iter(weights))
        weights[key] = weights[key] + 1.0
        write_checkpoint(self.path, metadata, weights)
        with self.assertRaisesRegex(ValueError, "model digest mismatch"):
            self.load()

    def test_nonfinite_save_preserves_valid_destination(self):
        self.save()
        old = self.path.read_bytes()
        with torch.no_grad():
            next(self.model.parameters()).flatten()[0] = float("nan")
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(self.path.read_bytes(), old)

    def test_reject_sft_checkpoint_by_format(self):
        self.save()
        metadata, tensors = read_checkpoint(self.path)
        write_checkpoint(self.path, {**metadata, "format": "arabic_llm.sft_weights"}, tensors)
        with self.assertRaisesRegex(ValueError, "unsupported GRPO"):
            self.load()

    def test_zero_update_grpo_lineage_and_weights(self):
        start = model_digest(self.model)
        binding = replace(self.binding, stage="grpo", successful_updates=0,
                          parent_model_sha256=start, reference_model_sha256=start)
        save_grpo_checkpoint(self.path, self.model, binding)
        self.assertEqual(model_digest(self.load(binding)), start)
        with torch.no_grad():
            next(self.model.parameters()).flatten()[0] += 1
        with self.assertRaisesRegex(ValueError, "zero-update"):
            save_grpo_checkpoint(self.path, self.model, binding)
