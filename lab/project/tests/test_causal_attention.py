"""CH08: unit and reference checks for causal multi-head attention."""
import io
import math
import unittest

import torch
from torch.nn import functional as F

from arabic_llm.causal_attention import (
    CausalMultiHeadAttention,
    causal_scaled_dot_product_attention as causal_attention,
)


def random_qkv(b=2, h=3, t=5, dk=4, dv=2, dtype=torch.float64):
    g = torch.Generator().manual_seed(173)
    return tuple(
        torch.randn(s, dtype=dtype, generator=g)
        for s in ((b, h, t, dk), (b, h, t, dk), (b, h, t, dv))
    )


class CausalAttentionTests(unittest.TestCase):

    def test_manual_uniform_scores(self):
        q = k = torch.zeros((1, 1, 3, 2), dtype=torch.float64)
        v = torch.tensor([[[[2.], [6.], [10.]]]], dtype=torch.float64)
        context, w = causal_attention(q, k, v)
        expected = torch.tensor([[[[1., 0., 0.], [.5, .5, 0.], [1/3, 1/3, 1/3]]]],
                                dtype=torch.float64)
        torch.testing.assert_close(w, expected)
        torch.testing.assert_close(context, torch.tensor([[[[2.], [4.], [6.]]]],
                                                         dtype=torch.float64))

    def test_manual_nonuniform_head_scale(self):
        q = torch.tensor([[[[1., 0.], [1., 0.]]]], dtype=torch.float64)
        k = torch.tensor([[[[2., 1.], [-1., 1.]]]], dtype=torch.float64)
        v = torch.tensor([[[[2.], [8.]]]], dtype=torch.float64)
        context, w = causal_attention(q, k, v)
        a = 1.0 / (1.0 + math.exp(-3.0 / math.sqrt(2)))
        expected = torch.tensor([[[[2.], [2*a + 8*(1-a)]]]], dtype=torch.float64)
        torch.testing.assert_close(context, expected)
        self.assertAlmostEqual(w[0, 0, 1, 0].item(), a)

    def test_reference_sdpa_outputs(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                q, k, v = random_qkv(dtype=dtype)
                y, w = causal_attention(q, k, v)
                reference = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0)
                torch.testing.assert_close(y, reference)
                triangular = torch.ones(5, 5, dtype=torch.bool).tril()
                self.assertEqual(w.masked_select(~triangular).count_nonzero().item(), 0)

    def test_reference_masked_forward_backward(self):
        q, k, v = random_qkv()
        actual = tuple(x.requires_grad_() for x in (q, k, v))
        reference = tuple(x.detach().clone().requires_grad_() for x in actual)
        mask = torch.tensor([[False, True, False, True, True], [False]*5])
        y, w = causal_attention(*actual, valid_mask=mask)
        keep = torch.ones(5, 5, dtype=torch.bool).tril()[None, None]
        keep = keep & mask[:, None, None, :] & mask[:, None, :, None]
        # the empty-rows reference uses a temporary position, then zeroes the output.
        first = (torch.arange(5) == 0)[None, None, None, :]
        safe_keep = keep | (first & ~keep.any(dim=-1, keepdim=True))
        yr = F.scaled_dot_product_attention(*reference, attn_mask=safe_keep, dropout_p=0)
        yr = yr.masked_fill(~mask[:, None, :, None], 0)
        torch.testing.assert_close(y, yr, atol=1e-12, rtol=1e-10)
        upstream = torch.arange(y.numel(), dtype=y.dtype).reshape_as(y) / y.numel()
        grads = torch.autograd.grad((y * upstream).sum(), actual)
        grads_ref = torch.autograd.grad((yr * upstream).sum(), reference)
        for got, ref in zip(grads, grads_ref):
            torch.testing.assert_close(got, ref, atol=1e-11, rtol=1e-10)
            self.assertTrue(torch.isfinite(got).all().item())
        torch.testing.assert_close(w.sum(dim=-1), mask[:, None].expand(2, 3, 5).to(w.dtype))

    def test_future_keys_values_cannot_change_past(self):
        q, k, v = random_qkv()
        baseline, w = causal_attention(q, k, v)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, 3:] += 17
        v2[:, :, 3:] -= 13
        new, wnew = causal_attention(q, k2, v2)
        torch.testing.assert_close(new[:, :, :3], baseline[:, :, :3], atol=0, rtol=0)
        torch.testing.assert_close(wnew[:, :, :3], w[:, :, :3], atol=0, rtol=0)
        self.assertGreater((new[:, :, 3:] - baseline[:, :, 3:]).abs().max().item(), 1e-6)

    def test_future_gradients_are_zero(self):
        tensors = tuple(x.requires_grad_() for x in random_qkv())
        context, w = causal_attention(*tensors)
        objective = context[:, :, :3].square().sum() + w[:, :, :3].square().sum()
        grads = torch.autograd.grad(objective, tensors)
        for grad in grads:
            self.assertEqual(grad[:, :, 3:].count_nonzero().item(), 0)
            self.assertGreater(grad[:, :, :3].abs().max().item(), 0)

    def test_mask_left_interior_and_all_padding(self):
        q = k = torch.zeros((2, 2, 5, 1))
        v = torch.tensor([1., 2., 8., 4., 12.]).expand(2, 2, 5).unsqueeze(-1)
        mask = torch.tensor([[False, True, False, True, True], [False]*5])
        y, w = causal_attention(q, k, v, valid_mask=mask)
        expected = torch.tensor([0., 2., 0., 3., 6.]).expand(2, 5)
        torch.testing.assert_close(y[0, :, :, 0], expected)
        self.assertEqual(y[1].count_nonzero().item(), 0)
        self.assertEqual(w[1].count_nonzero().item(), 0)
        self.assertEqual(w[0, :, :, ~mask[0]].count_nonzero().item(), 0)
        self.assertEqual(w[0, :, ~mask[0], :].count_nonzero().item(), 0)

    def test_all_padding_backward(self):
        q, k, v = (x.requires_grad_() for x in random_qkv())
        y, w = causal_attention(q, k, v, valid_mask=torch.zeros(2, 5, dtype=torch.bool))
        (y.sum()+w.sum()).backward()
        self.assertEqual(y.count_nonzero().item(), 0)
        self.assertEqual(w.count_nonzero().item(), 0)
        for x in (q, k, v):
            self.assertTrue(torch.isfinite(x.grad).all().item())
            self.assertEqual(x.grad.count_nonzero().item(), 0)

    def test_masked_inputs_have_zero_grad(self):
        q, k, v = (x.requires_grad_() for x in random_qkv())
        mask = torch.tensor([[True, False, True, False, True], [True]*5])
        y, w = causal_attention(q, k, v, valid_mask=mask)
        (y.square().sum()+w.square().sum()).backward()
        for x in (q, k, v):
            self.assertEqual(x.grad[0, :, ~mask[0]].count_nonzero().item(), 0)
            self.assertGreater(x.grad[0, :, mask[0]].abs().max().item(), 0)

    def test_length_one(self):
        q, k, v = random_qkv(t=1)
        y, w = causal_attention(q, k, v)
        torch.testing.assert_close(y, v, atol=0, rtol=0)
        torch.testing.assert_close(w, torch.ones_like(w), atol=0, rtol=0)

    def test_low_precision(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q, k, v = random_qkv(dtype=dtype)
                actual = causal_attention(q, k, v)
                ref = causal_attention(q.float(), k.float(), v.float())
                for got, expected in zip(actual, ref):
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got, expected.to(dtype), atol=0, rtol=0)

    def test_autocast_preserves_explicit_work_precision(self):
        q, k, v = random_qkv(dtype=torch.float32)
        ref = causal_attention(q, k, v)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = causal_attention(q, k, v)
        for got, expected in zip(actual, ref):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_noncontiguous_head_inputs(self):
        q, k, v = random_qkv()
        transposed = (x.transpose(2, 3).contiguous().transpose(2, 3) for x in (q, k, v))
        y, w = causal_attention(*transposed)
        reference = causal_attention(q, k, v)
        torch.testing.assert_close(y, reference[0])
        torch.testing.assert_close(w, reference[1])

    def test_bad_shapes(self):
        q, k, v = random_qkv()
        for args in ((q[0], k, v), (q[:, :, :0], k, v),
                     (q, k[:, :, :-1], v), (q, k[..., :-1], v),
                     (q, k, v[:, :-1])):
            with self.subTest(shape=tuple(x.shape for x in args)):
                with self.assertRaises(ValueError):
                    causal_attention(*args)

    def test_bad_dtypes_or_values(self):
        q, k, v = random_qkv()
        with self.assertRaises(TypeError):
            causal_attention(q, k.float(), v)
        with self.assertRaises(TypeError):
            causal_attention(q.long(), k, v)
        with self.assertRaises(TypeError):
            causal_attention(None, k, v)
        q = q.clone()
        q[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            causal_attention(q, k, v)

    def test_bad_masks(self):
        q, k, v = random_qkv()
        with self.assertRaises(TypeError):
            causal_attention(q, k, v, valid_mask=torch.ones(2, 5))
        with self.assertRaises(ValueError):
            causal_attention(q, k, v, valid_mask=torch.ones(2, 6, dtype=torch.bool))

    def test_reject_nonfinite_dot_product(self):
        q = k = v = torch.full((1, 1, 2, 2), 1e30)
        with self.assertRaises(ValueError):
            causal_attention(q, k, v)

    def test_gradcheck(self):
        mask = torch.tensor([[False, True, True]])
        tensors = tuple(x.requires_grad_() for x in random_qkv(b=1, h=1, t=3, dk=2, dv=2))
        self.assertTrue(torch.autograd.gradcheck(
            lambda q, k, v: causal_attention(q, k, v, valid_mask=mask), tensors))


class MultiHeadAttentionTests(unittest.TestCase):

    def test_shapes_and_parameters(self):
        m = CausalMultiHeadAttention(64, 4)
        x = torch.randn(2, 5, 64)
        y, w = m(x)
        self.assertEqual(tuple(y.shape), (2, 5, 64))
        self.assertEqual(tuple(w.shape), (2, 4, 5, 5))
        self.assertEqual(m.head_dim, 16)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 16384)
        self.assertEqual(len(list(m.parameters())), 4)

    def test_torch_mha_reference_forward_backward(self):
        d, h, t = 12, 3, 5
        m = CausalMultiHeadAttention(d, h, dtype=torch.float64)
        ref = torch.nn.MultiheadAttention(d, h, dropout=0, bias=False, batch_first=True,
                                          dtype=torch.float64)
        with torch.no_grad():
            ref.in_proj_weight.copy_(torch.cat([m.qkv.q_weight, m.qkv.k_weight, m.qkv.v_weight], 0))
            ref.out_proj.weight.copy_(m.out_weight)
        x = torch.randn(2, t, d, generator=torch.Generator().manual_seed(7),
                        dtype=torch.float64, requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        y, w = m(x)
        yr, wr = ref(xr, xr, xr, attn_mask=torch.ones(t, t, dtype=torch.bool).triu(1),
                     average_attn_weights=False)
        torch.testing.assert_close(y, yr, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(w, wr, atol=1e-12, rtol=1e-10)
        (y.square().sum()+w.square().sum()).backward()
        (yr.square().sum()+wr.square().sum()).backward()
        torch.testing.assert_close(x.grad, xr.grad, atol=1e-11, rtol=1e-10)
        for actual, reference in zip(
                (m.qkv.q_weight.grad, m.qkv.k_weight.grad, m.qkv.v_weight.grad),
                ref.in_proj_weight.grad.chunk(3, dim=0)):
            torch.testing.assert_close(actual, reference, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(m.out_weight.grad, ref.out_proj.weight.grad, atol=1e-11, rtol=1e-10)

    def test_prefix_equivalence_and_suffix_change(self):
        m = CausalMultiHeadAttention(8, 2, dtype=torch.float64)
        x = torch.randn(2, 5, 8, dtype=torch.float64)
        baseline, weights = m(x)
        x2 = x.clone()
        x2[:, 3:] += 8
        perturbed, _ = m(x2)
        torch.testing.assert_close(baseline[:, :3], perturbed[:, :3], atol=0, rtol=0)
        prefix, prefix_weights = m(x[:, :3])
        torch.testing.assert_close(baseline[:, :3], prefix, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(weights[:, :, :3, :3], prefix_weights, atol=1e-12, rtol=1e-10)
        self.assertGreater((baseline[:, 3:] - perturbed[:, 3:]).abs().max().item(), 1e-6)

    def test_no_future_gradient_from_prefix(self):
        m = CausalMultiHeadAttention(12, 3)
        x = torch.randn(2, 5, 12, requires_grad=True)
        y, w = m(x)
        (y[:, :3].square().sum()+w[:, :, :3].square().sum()).backward()
        self.assertEqual(x.grad[:, 3:].count_nonzero().item(), 0)
        self.assertGreater(x.grad[:, :3].abs().max().item(), 0)
        for p in m.parameters():
            self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_padding_invariance_and_gradients(self):
        m = CausalMultiHeadAttention(8, 2, dtype=torch.float64)
        x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[False, True, True, False, True], [False]*5])
        y, w = m(x, valid_mask=mask)
        x2 = x.detach().clone()
        x2[~mask] += 100
        y2, w2 = m(x2, valid_mask=mask)
        torch.testing.assert_close(y, y2, atol=0, rtol=0)
        torch.testing.assert_close(w, w2, atol=0, rtol=0)
        self.assertEqual(y[~mask].count_nonzero().item(), 0)
        (y.square().sum()+w.square().sum()).backward()
        self.assertEqual(x.grad[~mask].count_nonzero().item(), 0)

    def test_serialization(self):
        m = CausalMultiHeadAttention(8, 2, seed=123)
        other = CausalMultiHeadAttention(8, 2, seed=456)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        other.load_state_dict(torch.load(buf, weights_only=True))
        x = torch.randn(1, 3, 8)
        for actual, expected in zip(m(x), other(x)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_initialization_local_and_deterministic(self):
        state = torch.random.get_rng_state()
        m = CausalMultiHeadAttention(8, 2, seed=42)
        o = CausalMultiHeadAttention(8, 2, seed=42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for a, b in zip(m.parameters(), o.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertFalse(torch.equal(m.out_weight, m.qkv.q_weight))

    def test_low_precision_dtype_and_finite_backward(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                m = CausalMultiHeadAttention(8, 2, dtype=dtype)
                x = torch.randn(2, 4, 8, dtype=dtype, requires_grad=True) / 3
                y, w = m(x)
                self.assertEqual(y.dtype, dtype)
                self.assertEqual(w.dtype, dtype)
                y.float().square().mean().backward()
                for p in m.parameters():
                    self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_invalid_config_and_input(self):
        for d, h in ((7, 3), (0, 1), (4, 0), (4, True), (True, 1)):
            with self.subTest(d=d, h=h):
                with self.assertRaises(ValueError):
                    CausalMultiHeadAttention(d, h)
        m = CausalMultiHeadAttention(8, 2)
        with self.assertRaises(ValueError):
            m(torch.randn(2, 5, 9))
        with self.assertRaises(TypeError):
            m(torch.randn(2, 5, 8, dtype=torch.float64))

    def test_single_head(self):
        m = CausalMultiHeadAttention(4, 1)
        x = torch.randn(2, 3, 4)
        q, k, v = m.qkv(x)
        context, w = causal_attention(q[:, None], k[:, None], v[:, None])
        y, actual_w = m(x)
        torch.testing.assert_close(y, context[:, 0] @ m.out_weight.T, atol=0, rtol=0)
        torch.testing.assert_close(actual_w, w, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
