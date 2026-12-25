"""CH32: real storage, lineage soundness and FP32 rebuilding (not training)."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from arabic_llm.checkpoint_io import read_checkpoint, write_checkpoint
from arabic_llm.kv_cache import KVCache
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.quantized_checkpoint import load_quantized_checkpoint, save_quantized_checkpoint
from arabic_llm.sft_checkpoint import _weights_digest, model_digest
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.weight_quantization import quantize_matrix, dequantize_matrix


class QuantizedCheckpointTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tokenizer_path = self.root / "tokenizer.json"
        ByteBPETokenizer().save(self.tokenizer_path)
        digest = sha256(self.tokenizer_path.read_bytes()).hexdigest()
        self.config = ModelConfig(
            profile="ch32_checkpoint_test", vocab_size=259, context_length=16,
            d_model=8, n_layers=1, n_q_heads=2, n_kv_heads=1, head_dim=4,
            ffn_hidden_dim=11, binding_mode="frozen", tokenizer_sha256=digest,
        )
        self.model = PackedDecoderLM(self.config, seed=7)
        self.source_digest = model_digest(self.model)
        self.source_checkpoint = "8" * 64  # fixture only; the real source is pinned in the runner
        self.path = self.root / "quant.ckpt"

    def params(self, **updates):
        return dict(bits=4, group_size=6, source_checkpoint_sha256=self.source_checkpoint,
                    source_model_sha256=self.source_digest, tokenizer_path=self.tokenizer_path) | updates

    def save(self, path=None, **updates):
        return save_quantized_checkpoint(path or self.path, self.model, **self.params(**updates))

    def load(self, path=None, config=None, **updates):
        return load_quantized_checkpoint(path or self.path, model_config=config or self.config,
                                         **self.params(**updates))

    def repack(self, metadata, tensors, *, update_payload_digest=False):
        if update_payload_digest:
            metadata["quantized_payload_sha256"] = _weights_digest(tensors)
        # a test attacking the container with valid internal ZIP and SHA-256.
        write_checkpoint(self.path, metadata, tensors)

    def test_roundtrip_both_bits_and_weights_unchanged(self):
        for bits in (8, 4):
            with self.subTest(bits=bits):
                target = self.root / f"q{bits}.ckpt"
                self.model.train()
                snapshot = {k: v.clone() for k, v in self.model.state_dict().items()}
                rng = torch.random.get_rng_state().clone()
                meta = self.save(target, bits=bits)
                restored, loaded_meta = self.load(target, bits=bits)
                self.assertEqual(meta, loaded_meta)
                self.assertIsNot(restored, self.model)
                self.assertIs(restored.lm_head_weight, restored.token_embedding.weight)
                self.assertTrue(self.model.training)
                self.assertFalse(any(m.training for m in restored.modules()))
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in restored.parameters()))
                self.assertEqual(model_digest(self.model), self.source_digest)
                self.assertEqual(model_digest(restored), meta["reconstructed_model_sha256"])
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                for name, original in snapshot.items():
                    self.assertTrue(torch.equal(original, self.model.state_dict()[name]))
                    expected = dequantize_matrix(quantize_matrix(original, bits, 6)) if original.ndim == 2 else original
                    self.assertTrue(torch.equal(expected, restored.state_dict()[name]), name)
                    self.assertNotEqual(restored.state_dict()[name].data_ptr(), self.model.state_dict()[name].data_ptr())

    def test_loaded_model_supports_ch31_cache_and_full_prefix(self):
        self.save()
        # the loading itself may run inside inference_mode; the model's parameters are ordinary.
        with torch.inference_mode():
            loaded, _ = self.load()
        x = torch.tensor([[257, 33, 44, 55]], dtype=torch.long)
        cache = KVCache(loaded)
        first = cache.forward(x[:, :3])
        second = cache.forward(x[:, 3:])
        with torch.inference_mode():
            reference = loaded(x, segment_ids=torch.zeros_like(x),
                               position_ids=torch.arange(4).unsqueeze(0),
                               valid_mask=torch.ones_like(x, dtype=torch.bool))
        torch.testing.assert_close(torch.cat((first, second), 1), reference, atol=3e-5, rtol=1e-5)

    def test_actual_payload_accounting_and_no_duplicate_embedding(self):
        for bits in (8, 4):
            with self.subTest(bits=bits):
                path = self.root / f"size{bits}.ckpt"
                self.save(path, bits=bits)
                meta, tensors = read_checkpoint(path)
                expected = {}
                for name, tensor in self.model.state_dict().items():
                    expected[name] = tensor.numel()
                    if tensor.ndim == 2:
                        n = (tensor.shape[1] + 5) // 6
                        self.assertEqual(tensors["codes/" + name].shape,
                                         (tensor.shape[0], n, 6 * bits // 8))
                        self.assertEqual(tensors["scales/" + name].shape, (tensor.shape[0], n))
                        self.assertEqual(tensors["codes/" + name].dtype, torch.uint8)
                        self.assertEqual(tensors["scales/" + name].dtype, torch.float32)
                    else:
                        self.assertTrue(torch.equal(tensors["fp32/" + name], tensor))
                self.assertIn("codes/token_embedding.weight", tensors)
                self.assertNotIn("codes/output_weight", tensors)
                stats = meta["stats"]
                payload = sum(t.numel() * t.element_size() for t in tensors.values())
                self.assertEqual(stats["original_parameter_count"], sum(expected.values()))
                self.assertEqual(stats["original_fp32_bytes"], sum(expected.values()) * 4)
                self.assertEqual(stats["payload_bytes"], payload)
                self.assertEqual(stats["compression_ratio"], sum(expected.values()) * 4 / payload)
                self.assertEqual(stats["code_bytes"] + stats["scale_bytes"] + stats["passthrough_bytes"], payload)
                self.assertGreater(stats["padding_values"], 0)
                self.assertGreater(path.stat().st_size, payload)

    def test_untied_model_preserves_separate_head(self):
        self.config = replace(self.config, tie_embeddings=False)
        self.model = PackedDecoderLM(self.config, seed=7)
        self.source_digest = model_digest(self.model)
        self.save()
        restored, _ = self.load()
        _, tensors = read_checkpoint(self.path)
        self.assertIn("codes/token_embedding.weight", tensors)
        self.assertIn("codes/output_weight", tensors)
        self.assertIsNot(restored.lm_head_weight, restored.token_embedding.weight)

    def test_deterministic_files_and_existing_path_protection(self):
        old = self.save()
        original = self.path.read_bytes()
        duplicate = self.root / "new.ckpt"
        self.assertEqual(old, self.save(duplicate))
        self.assertEqual(original, duplicate.read_bytes())
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(original, self.path.read_bytes())
        link = self.root / "existing_source.ckpt"
        link.symlink_to(self.path)
        with self.assertRaises(FileExistsError):
            self.save(link)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual([], list(self.root.glob(".ch32_*")))

    def test_bad_source_model_digest_and_nonfinite_save_rejected(self):
        with self.assertRaisesRegex(ValueError, "source model digest mismatch"):
            self.save(source_model_sha256="7" * 64)
        self.assertFalse(self.path.exists())
        with torch.no_grad():
            next(self.model.parameters()).flatten()[0] = float("nan")
        with self.assertRaises(ValueError):
            self.save()
        self.assertFalse(self.path.exists())

    def test_lineage_binding_and_tokenizer_bytes(self):
        self.save()
        for changes in (
            {"bits": 8}, {"group_size": 8}, {"source_checkpoint_sha256": "7"*64},
            {"source_model_sha256": "7"*64},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "lineage binding"):
                self.load(**changes)
        with self.assertRaisesRegex(ValueError, "lineage binding"):
            self.load(config=replace(self.config, profile="foreign"))
        self.tokenizer_path.write_bytes(self.tokenizer_path.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError, "tokenizer SHA-256 mismatch"):
            self.load()

    def test_type_checks(self):
        for changes in (
            {"bits": True}, {"bits": 16}, {"group_size": False}, {"group_size": 3},
            {"source_checkpoint_sha256": "x"}, {"source_model_sha256": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.save(**changes)
            self.assertFalse(self.path.exists())

    def test_corrupt_archive_rejected(self):
        self.save()
        data = self.path.read_bytes()
        self.path.write_bytes(data[:-19])
        with self.assertRaises(ValueError):
            self.load()

    def test_repacked_payload_digest_mismatch(self):
        self.save()
        meta, tensors = read_checkpoint(self.path)
        key = next(k for k in tensors if k.startswith("codes/"))
        tensors[key].reshape(-1)[0] ^= 1
        self.repack(meta, tensors)
        with self.assertRaisesRegex(ValueError, "payload digest mismatch"):
            self.load()

    def test_repacked_reserved_code_invalid_shape_scale_or_wrong_tensor_keys(self):
        self.save()
        meta, original = read_checkpoint(self.path)
        code_key = next(k for k in original if k.startswith("codes/"))
        scale_key = next(k for k in original if k.startswith("scales/"))
        self.assertTrue(code_key)
        for case in ("reserved", "shape", "dtype", "scale", "passthrough", "missing", "extra"):
            with self.subTest(case=case), self.assertRaises((ValueError, TypeError)):
                tensors = {name: t.clone() for name, t in original.items()}
                if case == "reserved":
                    tensors[code_key].reshape(-1)[0] = 255
                elif case == "shape":
                    tensors[code_key] = tensors[code_key].flatten()[:-1].clone()
                elif case == "dtype":
                    tensors[code_key] = tensors[code_key].to(torch.float32)
                elif case == "scale":
                    tensors[scale_key].reshape(-1)[0] = 0
                elif case == "passthrough":
                    key = next(k for k in tensors if k.startswith("fp32/"))
                    tensors[key] = tensors[key].to(torch.float64)
                elif case == "missing":
                    del tensors[code_key]
                else:
                    tensors["unexpected"] = torch.zeros(1)
                self.repack(dict(meta), tensors, update_payload_digest=True)
                self.load()

    def test_recomputed_stats_and_reconstructed_digest_enforced(self):
        self.save()
        meta, tensors = read_checkpoint(self.path)
        for updated in (
            dict(meta, stats=dict(meta["stats"], payload_bytes=1)),
            dict(meta, stats=dict(meta["stats"], quantized_matrix_count=True)),
            dict(meta, reconstructed_model_sha256="0" * 64),
        ):
            with self.subTest(updated=updated["stats"]), self.assertRaises(ValueError):
                self.repack(updated, tensors)
                self.load()

    def test_reject_extra_metadata_and_boolean_version(self):
        self.save()
        meta, tensors = read_checkpoint(self.path)
        for changed in (dict(meta, extra=1), dict(meta, version=True), dict(meta, bits=4.0),
                        dict(meta, architecture=dict(meta["architecture"], dtype="fp16"))):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "lineage binding"):
                self.repack(changed, tensors)
                self.load()
