"""CH13: the equations, the transforms and the causality of RoPE, and the cumulative integration tests."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from arabic_llm.classical_checkpoint import save_classical_checkpoint
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.causal_attention import CausalMultiHeadAttention
from arabic_llm.rmsnorm_ablation import RMSNormAblation
from arabic_llm.rope import RotaryEmbedding
from arabic_llm.rope_attention import RoPECausalMultiHeadAttention
from arabic_llm.rope_decoder import RoPEDecoderLM
from arabic_llm.tensor_batch import collate_content_ids


def randn(shape, dtype=torch.float64, seed=2026):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtype)


def scalar_rotate(x, offset=0, base=10000.0):
    """An independent reference with Python loops and math computation, operating on adjacent pairs."""
    b, h, t, d = x.shape
    rows = x.detach().double().tolist()
    output = []
    for batch in range(b):
        heads = []
        for head in range(h):
            tokens = []
            for pos in range(t):
                row = []
                for i in range(d // 2):
                    a, bb = rows[batch][head][pos][2*i:2*i+2]
                    theta = (pos + offset) * base**(-2*i/d)
                    c, s = math.cos(theta), math.sin(theta)
                    row.extend((a*c - bb*s, a*s + bb*c))
                tokens.append(row)
            heads.append(tokens)
        output.append(heads)
    return torch.tensor(output, dtype=x.dtype, device=x.device)


class RotaryEmbeddingTests(unittest.TestCase):
    def test_manual_two_coordinates(self):
        x = torch.tensor([[[[1., 0.]]]], dtype=torch.float64)
        y = RotaryEmbedding(2)(x, offset=1)
        expected = torch.tensor([[[[math.cos(1), math.sin(1)]]]], dtype=x.dtype)
        torch.testing.assert_close(y, expected, rtol=1e-13, atol=1e-13)

    def test_adjacent_pairs_not_split_half(self):
        x = torch.tensor([[[[1., 2., 3., 4.]]]], dtype=torch.float64)
        expected = torch.tensor([[[[
            math.cos(1)-2*math.sin(1), math.sin(1)+2*math.cos(1),
            3*math.cos(.01)-4*math.sin(.01), 3*math.sin(.01)+4*math.cos(.01)
        ]]]], dtype=x.dtype)
        torch.testing.assert_close(RotaryEmbedding(4)(x, offset=1), expected,
                                   rtol=1e-13, atol=1e-13)

    def test_position_zero_identity(self):
        x = randn((2, 3, 1, 8))
        self.assertTrue(torch.equal(RotaryEmbedding(8)(x), x))

    def test_scalar_fp64_nontrivial_offset(self):
        x = randn((2, 3, 5, 8))
        torch.testing.assert_close(RotaryEmbedding(8)(x, offset=11),
                                   scalar_rotate(x, offset=11), rtol=1e-11, atol=1e-12)

    def test_scalar_fp32(self):
        x = randn((2, 3, 5, 8), torch.float32)
        torch.testing.assert_close(RotaryEmbedding(8)(x, offset=7),
                                   scalar_rotate(x, offset=7), rtol=1e-5, atol=2e-6)

    def test_scalar_custom_base(self):
        x = randn((1, 2, 6, 12))
        torch.testing.assert_close(RotaryEmbedding(12, base=73)(x, offset=3),
                                   scalar_rotate(x, offset=3, base=73), rtol=1e-12, atol=1e-12)

    def test_low_precision_fp16(self):
        x = randn((2, 2, 5, 8), torch.float32).half().requires_grad_()
        y = RotaryEmbedding(8)(x, offset=9)
        self.assertEqual(y.dtype, x.dtype)
        torch.testing.assert_close(y, scalar_rotate(x, offset=9), rtol=2e-3, atol=2e-3)
        y.float().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_low_precision_bf16(self):
        x = randn((2, 2, 5, 8), torch.float32).bfloat16().requires_grad_()
        y = RotaryEmbedding(8)(x, offset=9)
        self.assertEqual(y.dtype, x.dtype)
        torch.testing.assert_close(y, scalar_rotate(x, offset=9), rtol=1e-2, atol=1e-2)
        y.float().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_autocast_keeps_work_dtype(self):
        x = randn((1, 2, 4, 8), torch.float32)
        mod = RotaryEmbedding(8)
        expected = mod(x, offset=4)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = mod(x, offset=4)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, expected))

    def test_euclidean_norm_preserved(self):
        x = randn((2, 3, 9, 16))
        y = RotaryEmbedding(16)(x, offset=16)
        torch.testing.assert_close(y.square().sum(-1), x.square().sum(-1),
                                   rtol=1e-13, atol=1e-12)

    def test_each_pair_norm_preserved(self):
        x = randn((1, 5, 7, 16))
        y = RotaryEmbedding(16)(x, offset=9)
        torch.testing.assert_close(y.reshape(1, 5, 7, 8, 2).square().sum(-1),
                                   x.reshape(1, 5, 7, 8, 2).square().sum(-1),
                                   rtol=1e-12, atol=1e-12)

    def test_relative_dot_independent_of_common_shift(self):
        q, k = randn((1, 2, 7, 8)), randn((1, 2, 7, 8), seed=17)
        mod = RotaryEmbedding(8)
        scores0 = mod(q, offset=0) @ mod(k, offset=0).transpose(-2, -1)
        scores1 = mod(q, offset=13) @ mod(k, offset=13).transpose(-2, -1)
        torch.testing.assert_close(scores0, scores1, rtol=1e-12, atol=1e-12)

    def test_relative_dot_formula(self):
        q, k = torch.tensor([[[[2., -1., 3., 4.]]]], dtype=torch.float64), torch.tensor(
            [[[[5., 6., 7., -8.]]]], dtype=torch.float64)
        mod = RotaryEmbedding(4)
        m, n = 3, 14
        lhs = (mod(q, offset=m) * mod(k, offset=n)).sum().item()
        expected = 0.0
        for i, (a, b, u, v) in enumerate(((2, -1, 5, 6), (3, 4, 7, -8))):
            theta = (n-m)*10000.0**(-2*i/4)
            expected += a*(u*math.cos(theta)-v*math.sin(theta)) + b*(u*math.sin(theta)+v*math.cos(theta))
        self.assertAlmostEqual(lhs, expected, places=11)

    def test_different_relative_displacements_change_dot(self):
        x = torch.tensor([[[[1., 0.]]]], dtype=torch.float64)
        mod = RotaryEmbedding(2)
        self.assertNotAlmostEqual((mod(x, offset=3) * mod(x, offset=9)).sum().item(),
                                  (mod(x, offset=3) * mod(x, offset=10)).sum().item())

    def test_slice_with_offset_matches_full(self):
        x = randn((2, 3, 10, 8))
        mod = RotaryEmbedding(8)
        torch.testing.assert_close(mod(x)[:, :, 4:8], mod(x[:, :, 4:8], offset=4),
                                   rtol=0, atol=0)

    def test_noncontiguous_input(self):
        x = randn((1, 5, 3, 8)).transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        torch.testing.assert_close(RotaryEmbedding(8)(x, offset=2),
                                   scalar_rotate(x, offset=2), rtol=1e-12, atol=1e-12)

    def test_zero_input(self):
        x = torch.zeros(2, 3, 4, 8, dtype=torch.float64)
        self.assertTrue(torch.equal(RotaryEmbedding(8)(x, offset=9), x))

    def test_analytical_input_gradient(self):
        x = randn((1, 2, 3, 8)).requires_grad_()
        up = randn(x.shape, seed=222)
        y = RotaryEmbedding(8)(x, offset=8)
        y.backward(up)
        # R^T g = rotation by the opposite angle, with same position sequence.
        expected = up.clone()
        for t in range(x.shape[-2]):
            for i in range(4):
                a, b = up[..., t, 2*i], up[..., t, 2*i+1]
                theta = (t+8)*10000.0**(-2*i/8)
                c, s = math.cos(theta), math.sin(theta)
                expected[..., t, 2*i] = a*c+b*s
                expected[..., t, 2*i+1] = -a*s+b*c
        torch.testing.assert_close(x.grad, expected, rtol=1e-12, atol=1e-12)

    def test_gradcheck(self):
        x = randn((1, 1, 3, 4)).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda z: RotaryEmbedding(4)(z, offset=7), (x,)))

    def test_no_parameters_or_persistent_buffers(self):
        mod = RotaryEmbedding(8)
        self.assertEqual(list(mod.parameters()), [])
        self.assertEqual(list(mod.buffers()), [])
        self.assertEqual(dict(mod.state_dict()), {})
        mod(randn((1, 1, 2, 8)))
        self.assertEqual(dict(mod.state_dict()), {})

    def test_preserves_global_rng(self):
        x = randn((1, 1, 2, 8))
        state = torch.random.get_rng_state().clone()
        RotaryEmbedding(8)(x, offset=9)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_constructor_rejects_odd_head_dim(self):
        with self.assertRaisesRegex(ValueError, "even"):
            RotaryEmbedding(7)

    def test_constructor_rejects_invalid_head_dim(self):
        for value in (0, -2, True, 2.0, "4"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RotaryEmbedding(value)

    def test_constructor_rejects_bad_context(self):
        for value in (0, -1, 2.5, True, "4", 2**63):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RotaryEmbedding(8, value)

    def test_constructor_rejects_invalid_base(self):
        for value in (-1, 0, 1, True, float("inf"), float("nan"), "10000", 10**400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RotaryEmbedding(8, base=value)

    def test_exact_context_boundary(self):
        x = randn((1, 2, 3, 4))
        self.assertEqual(RotaryEmbedding(4, 6)(x, offset=3).shape, x.shape)

    def test_rejects_out_of_context(self):
        x = randn((1, 2, 3, 4))
        for shift in (4, 6, 10**50):
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "max_context"):
                RotaryEmbedding(4, 6)(x, offset=shift)

    def test_rejects_bad_offset(self):
        x = randn((1, 2, 3, 4))
        for shift in (-1, True, 1.0, "1", None):
            with self.subTest(shift=shift), self.assertRaises(ValueError):
                RotaryEmbedding(4)(x, offset=shift)

    def test_rejects_nontensor(self):
        with self.assertRaises(TypeError):
            RotaryEmbedding(4)([[[[]]]])

    def test_rejects_bad_rank(self):
        with self.assertRaises(ValueError):
            RotaryEmbedding(4)(torch.zeros(2, 3, 4))

    def test_rejects_empty_shape(self):
        with self.assertRaises(ValueError):
            RotaryEmbedding(4)(torch.zeros(1, 0, 2, 4))

    def test_rejects_wrong_head_dim(self):
        with self.assertRaisesRegex(ValueError, "head_dim"):
            RotaryEmbedding(4)(torch.zeros(1, 1, 3, 6))

    def test_rejects_bad_dtype(self):
        with self.assertRaises(TypeError):
            RotaryEmbedding(4)(torch.zeros(1, 1, 2, 4, dtype=torch.int64))

    def test_rejects_meta(self):
        with self.assertRaises(ValueError):
            RotaryEmbedding(4)(torch.zeros(1, 1, 2, 4, device="meta"))

    def test_rejects_sparse(self):
        with self.assertRaises(ValueError):
            RotaryEmbedding(4)(torch.zeros(1, 1, 2, 4).to_sparse())

    def test_rejects_nonfinite(self):
        for value in (float("inf"), float("nan")):
            x = torch.zeros(1, 1, 2, 4)
            x[..., 2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                RotaryEmbedding(4)(x)

    def test_rare_frequency_underflow_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "inverse frequency underflow"):
            RotaryEmbedding(4, base=1e300)(torch.ones(1, 1, 2, 4))
        self.assertTrue(torch.isfinite(RotaryEmbedding(4, base=1e300)(
            torch.ones(1, 1, 2, 4, dtype=torch.float64))).all().item())

    def test_rejects_rotated_fp32_overflow(self):
        x = torch.full((1, 1, 1, 2), 3e38, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "rotated coordinates"):
            RotaryEmbedding(2)(x, offset=1)

    def test_rejects_fp16_cast_overflow(self):
        x = torch.full((1, 1, 1, 2), 65000., dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "returned rotary coordinates"):
            RotaryEmbedding(2)(x, offset=1)


class RoPEAttentionTests(unittest.TestCase):
    def test_shared_initial_parameters(self):
        old = CausalMultiHeadAttention(16, 4, seed=41)
        new = RoPECausalMultiHeadAttention(16, 4, seed=41)
        self.assertEqual(set(old.state_dict()), set(new.state_dict()))
        for n, p in old.state_dict().items():
            self.assertTrue(torch.equal(p, new.state_dict()[n]), n)

    def test_attention_independent_reference(self):
        mod = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64, seed=16)
        x = randn((2, 4, 8))
        mask = torch.tensor([[True, True, True, True], [True, False, True, False]])
        out, weights = mod(x, valid_mask=mask, offset=3)
        q, k, v = mod.qkv(x)

        def split(y):
            return y.reshape(2, 4, 2, 4).transpose(1, 2)
        q_rot, k_rot = scalar_rotate(split(q), 3), scalar_rotate(split(k), 3)
        v_unrot = split(v)
        scores = q_rot @ k_rot.transpose(-2, -1) / math.sqrt(4)
        positions = torch.arange(4)
        keep = (positions[:, None] >= positions[None, :])[None, None] & mask[:, None, :, None] & mask[:, None, None, :]
        scores = scores.masked_fill(~keep, float("-inf"))
        scores = torch.where(keep.any(-1, keepdim=True), scores, torch.zeros_like(scores))
        expected_weights = torch.softmax(scores, -1).masked_fill(~keep, 0.)
        merged = (expected_weights @ v_unrot).transpose(1, 2).reshape(2, 4, 8)
        expected_out = (merged @ mod.out_weight.T).masked_fill(~mask[..., None], 0.0)
        torch.testing.assert_close(weights, expected_weights, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(out, expected_out, rtol=1e-11, atol=1e-12)

    def test_rotates_q_k_not_v(self):
        mod = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)
        x = randn((1, 4, 8))
        q, k, v = mod.qkv(x)
        def split(y):
            return y.reshape(1, 4, 2, 4).transpose(1, 2)
        from arabic_llm.causal_attention import causal_scaled_dot_product_attention
        with patch("arabic_llm.rope_attention.causal_scaled_dot_product_attention",
                   wraps=causal_scaled_dot_product_attention) as mock:
            mod(x, offset=5)
        args = mock.call_args.args
        self.assertTrue(torch.equal(args[2], split(v)))
        torch.testing.assert_close(args[0], scalar_rotate(split(q), 5), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(args[1], scalar_rotate(split(k), 5), rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.equal(args[0], split(q)))

    def test_common_offset_does_not_change_attention_fp64(self):
        x = randn((2, 6, 12))
        mod = RoPECausalMultiHeadAttention(12, 3, dtype=torch.float64)
        a, w0 = mod(x)
        b, w1 = mod(x, offset=17)
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(w0, w1, rtol=1e-11, atol=1e-12)

    def test_common_offset_does_not_change_attention_fp32(self):
        x = randn((2, 6, 12), torch.float32)
        mod = RoPECausalMultiHeadAttention(12, 3)
        a, w0 = mod(x)
        b, w1 = mod(x, offset=17)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(w0, w1, rtol=1e-5, atol=2e-6)

    def test_single_token_matches_classic_even_at_offset(self):
        a = CausalMultiHeadAttention(8, 2, seed=321, dtype=torch.float64)
        b = RoPECausalMultiHeadAttention(8, 2, seed=321, dtype=torch.float64)
        x = randn((3, 1, 8))
        oa, wa = a(x)
        ob, wb = b(x, offset=11)
        self.assertTrue(torch.equal(oa, ob))
        self.assertTrue(torch.equal(wa, wb))

    def test_attention_weights_causal(self):
        x = randn((1, 5, 8))
        _, w = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)(x)
        self.assertEqual(w.shape, (1, 2, 5, 5))
        self.assertEqual(torch.count_nonzero(w.triu(1)).item(), 0)
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)),
                                   rtol=1e-12, atol=1e-12)

    def test_attention_future_change_cannot_affect_prefix(self):
        x = randn((1, 6, 8))
        m = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)
        y, _ = m(x)
        later = x.clone()
        later[:, 3:] += 120
        y2, _ = m(later)
        self.assertTrue(torch.equal(y[:, :3], y2[:, :3]))

    def test_attention_padding_mutation_cannot_affect_valid(self):
        x = randn((1, 5, 8))
        mask = torch.tensor([[False, True, True, False, True]])
        m = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)
        y, w = m(x, valid_mask=mask)
        changed = x.clone()
        changed[~mask] = -24.
        y2, w2 = m(changed, valid_mask=mask)
        self.assertTrue(torch.equal(y, y2))
        self.assertTrue(torch.equal(w, w2))
        self.assertEqual(torch.count_nonzero(y[~mask]).item(), 0)

    def test_attention_all_pad(self):
        x = randn((2, 4, 8)).requires_grad_()
        mask = torch.zeros((2, 4), dtype=torch.bool)
        y, w = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)(x, valid_mask=mask)
        self.assertEqual(torch.count_nonzero(y).item(), 0)
        self.assertEqual(torch.count_nonzero(w).item(), 0)
        (y.sum()+w.sum()).backward()
        self.assertEqual(torch.count_nonzero(x.grad).item(), 0)

    def test_attention_fp64_gradients(self):
        x = randn((2, 4, 8)).requires_grad_()
        mod = RoPECausalMultiHeadAttention(8, 2, dtype=torch.float64)
        out, w = mod(x)
        (out.square().sum()+w.square().sum()).backward()
        for p in [x, *mod.parameters()]:
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())
            self.assertGreater(torch.count_nonzero(p.grad).item(), 0)

    def test_attention_low_dtype_output(self):
        for dt in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dt):
                x = randn((1, 4, 8), torch.float32).to(dt).requires_grad_()
                mod = RoPECausalMultiHeadAttention(8, 2, dtype=dt)
                y, w = mod(x)
                self.assertEqual(y.dtype, dt)
                self.assertEqual(w.dtype, dt)
                y.float().square().sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_attention_rejects_odd_head_width(self):
        with self.assertRaises(ValueError):
            RoPECausalMultiHeadAttention(9, 3)

    def test_attention_rejects_offset_out_of_context(self):
        with self.assertRaisesRegex(ValueError, "max_context"):
            RoPECausalMultiHeadAttention(8, 2, 5)(randn((1, 4, 8), torch.float32), offset=2)


class RoPEDecoderTests(unittest.TestCase):
    @staticmethod
    def _tiny_config():
        return ClassicalConfig(vocab_size=259, max_context=8, embedding_dim=12,
                               num_heads=3, hidden_dim=24, num_layers=1, pad_id=256)

    def test_default_budget(self):
        model = RoPEDecoderLM(ClassicalConfig())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 197568)
        self.assertEqual(model.expected_parameter_count, 197568)

    def test_parameter_table_removed_and_shared_exact(self):
        cfg = ClassicalConfig()
        model = RoPEDecoderLM(cfg, seed=19)
        baseline = RMSNormAblation(cfg, seed=19)
        a, b = dict(model.named_parameters()), dict(baseline.named_parameters())
        self.assertEqual(set(b) - set(a), {"position_weight"})
        self.assertEqual(set(a) - set(b), set())
        self.assertFalse(hasattr(model, "position_weight"))
        self.assertFalse(any("position_weight" in n for n in model.state_dict()))
        for n, p in a.items():
            self.assertTrue(torch.equal(p, b[n]), n)

    def test_budget_general_config(self):
        cfg = self._tiny_config()
        model = RoPEDecoderLM(cfg)
        expected = cfg.expected_parameter_count - (2*cfg.num_layers+1)*cfg.embedding_dim - cfg.max_context*cfg.embedding_dim
        self.assertEqual(model.expected_parameter_count, expected)
        self.assertEqual(sum(p.numel() for p in model.parameters()), expected)

    def test_rope_decoder_leaves_global_rng_unchanged(self):
        state = torch.random.get_rng_state().clone()
        RoPEDecoderLM(self._tiny_config())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_rope_decoder_attention_and_norm_types(self):
        from arabic_llm.rmsnorm import RMSNorm
        cfg = self._tiny_config()
        model = RoPEDecoderLM(cfg, base=321.0)
        self.assertIsInstance(model.final_norm, RMSNorm)
        for block in model.blocks:
            self.assertIsInstance(block.norm1, RMSNorm)
            self.assertIsInstance(block.norm2, RMSNorm)
            self.assertIsInstance(block.attention, RoPECausalMultiHeadAttention)
            self.assertEqual(block.attention.rope.base, 321.)

    def test_rope_decoder_logits_and_dtype(self):
        m = RoPEDecoderLM(self._tiny_config(), dtype=torch.float64)
        x = torch.tensor([[0, 258, 12], [4, 7, 256]])
        logits = m(x)
        self.assertEqual(logits.shape, (2, 3, 259))
        self.assertEqual(logits.dtype, torch.float64)
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_rope_decoder_causality(self):
        m = RoPEDecoderLM(self._tiny_config(), dtype=torch.float64)
        a = torch.tensor([[3, 0, 9, 12, 15, 7]])
        b = torch.tensor([[3, 0, 9, 1, 8, 14]])
        self.assertTrue(torch.equal(m(a)[:, :3], m(b)[:, :3]))

    def test_rope_decoder_causal_prefix_when_length_changes(self):
        m = RoPEDecoderLM(self._tiny_config(), dtype=torch.float64)
        a = torch.tensor([[3, 0, 9]])
        b = torch.tensor([[3, 0, 9, 1, 8, 14]])
        torch.testing.assert_close(m(a), m(b)[:, :3], rtol=1e-12, atol=1e-12)

    def test_rope_decoder_padding_exact_zero(self):
        m = RoPEDecoderLM(self._tiny_config())
        x = torch.tensor([[0, 256, 258], [256, 256, 256]])
        logits = m(x)
        self.assertEqual(torch.count_nonzero(logits[x == 256]).item(), 0)

    def test_rope_decoder_left_pad_translation_invariance(self):
        m = RoPEDecoderLM(self._tiny_config(), dtype=torch.float64)
        a = torch.tensor([[3, 0, 9]])
        b = torch.tensor([[256, 256, 3, 0, 9]])
        torch.testing.assert_close(m(a), m(b)[:, 2:], rtol=1e-11, atol=1e-12)

    def test_rope_decoder_gradient_through_shared_layers(self):
        m = RoPEDecoderLM(self._tiny_config(), dtype=torch.float64)
        x = torch.tensor([[3, 5, 9, 256], [2, 4, 1, 7]])
        m(x).square().mean().backward()
        for name, p in m.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())
                self.assertGreater(torch.count_nonzero(p.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(m.token_embedding.weight.grad[256]).item(), 0)

    def test_training_step_from_ch11(self):
        cfg = self._tiny_config()
        m = RoPEDecoderLM(cfg)
        batch = collate_content_ids([[0, 1, 2], [2, 3]], vocab_size=259, max_context=8)
        before = evaluate_classical(m, [batch])
        p0 = m.lm_head_weight.detach().clone()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, foreach=False, fused=False)
        report = train_classical_epoch(m, [batch], opt, gradient_clip=1.)
        after = evaluate_classical(m, [batch])
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertFalse(torch.equal(p0, m.lm_head_weight))
        self.assertTrue(math.isfinite(before["mean_nll"]) and math.isfinite(after["mean_nll"]))

    def test_model_rejects_bad_mask(self):
        m = RoPEDecoderLM(self._tiny_config())
        x = torch.tensor([[3, 256, 4]])
        with self.assertRaisesRegex(ValueError, "must equal"):
            m(x, valid_mask=torch.ones_like(x, dtype=torch.bool))

    def test_model_rejects_context_overflow(self):
        m = RoPEDecoderLM(self._tiny_config())
        with self.assertRaisesRegex(ValueError, "max_context"):
            m(torch.zeros(1, 9, dtype=torch.long))

    def test_model_rejects_float_ids(self):
        with self.assertRaises(TypeError):
            RoPEDecoderLM(self._tiny_config())(torch.zeros(1, 4))

    def test_model_rejects_odd_head_width(self):
        cfg = ClassicalConfig(vocab_size=259, max_context=8, embedding_dim=9,
                              num_heads=3, hidden_dim=16, num_layers=1)
        with self.assertRaises(ValueError):
            RoPEDecoderLM(cfg)

    def test_model_does_not_expose_offset(self):
        m = RoPEDecoderLM(self._tiny_config())
        with self.assertRaises(TypeError):
            m(torch.tensor([[1, 2]]), offset=1)

    def test_old_checkpoint_layout_rejected_without_writing(self):
        model = RoPEDecoderLM(self._tiny_config())
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "parameter names differ"):
                save_classical_checkpoint(model, td, tokenizer_sha256="a"*64,
                                          training_config_sha256="b"*64,
                                          epoch=0, optimizer_steps=0)
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_classical_and_rms_state_dict_strict_load_rejected(self):
        cfg = self._tiny_config()
        for base in (ClassicalDecoderLM(cfg), RMSNormAblation(cfg)):
            with self.subTest(type=type(base)), self.assertRaises(RuntimeError):
                RoPEDecoderLM(cfg).load_state_dict(base.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
