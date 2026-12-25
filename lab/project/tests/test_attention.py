"""Tests of attention and the projections: the reference computation, the masks and the gradient."""
import math
import unittest

import torch
from torch.nn import functional as F

from arabic_llm.attention import QKVProjection, scaled_dot_product_attention


def _random(shape, *, seed=2026, dtype=torch.float64):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._original_threads)

    def test_hand_computed_example(self):
        # the scores after dividing by sqrt(2) are [1,0], then [0,1].
        q = torch.tensor([[[math.sqrt(2.0), 0.0], [0.0, math.sqrt(2.0)]]], dtype=torch.float64)
        k = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
        v = torch.tensor([[[2.0], [5.0]]], dtype=torch.float64)
        context, weights = scaled_dot_product_attention(q, k, v)
        p = math.e / (math.e + 1)
        expected_weights = torch.tensor([[[p, 1 - p], [1 - p, p]]], dtype=torch.float64)
        expected_context = torch.tensor(
            [[[2 * p + 5 * (1 - p)], [2 * (1 - p) + 5 * p]]], dtype=torch.float64
        )
        torch.testing.assert_close(weights, expected_weights, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(context, expected_context, rtol=1e-13, atol=1e-13)

    def test_reference_sdpa_masked_rectangular_forward_backward(self):
        q, k, v = (
            _random(shape, seed=i).requires_grad_()
            for i, shape in enumerate(((2, 3, 5), (2, 4, 5), (2, 4, 6)))
        )
        q_ref, k_ref, v_ref = (x.detach().clone().requires_grad_() for x in (q, k, v))
        key_mask = torch.tensor([[True, False, True, False], [False, True, True, True]])
        query_mask = torch.tensor([[True, False, True], [True, True, False]])
        context, weights = scaled_dot_product_attention(
            q, k, v, key_valid_mask=key_mask, query_valid_mask=query_mask
        )

        # an independent reference: PyTorch attention with a head axis, and the mask True=allowed.
        ref_context = F.scaled_dot_product_attention(
            q_ref.unsqueeze(1), k_ref.unsqueeze(1), v_ref.unsqueeze(1),
            attn_mask=key_mask[:, None, None, :],
            dropout_p=0.0, is_causal=False,
        ).squeeze(1).masked_fill(~query_mask[:, :, None], 0.0)

        raw = (q_ref @ k_ref.transpose(-2, -1)) / math.sqrt(5)
        ref_weights = F.softmax(raw.masked_fill(~key_mask[:, None, :], -math.inf), dim=-1)
        ref_weights = ref_weights.masked_fill(~query_mask[:, :, None], 0.0)
        self.assertEqual(context.shape, (2, 3, 6))
        self.assertEqual(weights.shape, (2, 3, 4))
        torch.testing.assert_close(context, ref_context, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(weights, ref_weights, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(weights.sum(-1), query_mask.to(weights.dtype))
        self.assertTrue((weights.masked_select(~key_mask[:, None, :]) == 0).all().item())
        self.assertTrue((context.masked_select(~query_mask[:, :, None]) == 0).all().item())

        upstream = _random(context.shape, seed=7)
        context.backward(upstream)
        ref_context.backward(upstream)
        for actual, expected in zip((q, k, v), (q_ref, k_ref, v_ref)):
            self.assertTrue(torch.isfinite(actual.grad).all().item())
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-11, atol=1e-12)
        for tensor, mask in ((q, query_mask), (k, key_mask), (v, key_mask)):
            self.assertTrue((tensor.grad.masked_select(~mask[:, :, None]) == 0).all().item())

    def test_gradcheck_with_masks(self):
        q, k, v = (
            _random(shape, seed=i).requires_grad_()
            for i, shape in enumerate(((1, 2, 2), (1, 3, 2), (1, 3, 2)))
        )
        km = torch.tensor([[True, False, True]])
        qm = torch.tensor([[True, False]])

        def function(*args):
            return scaled_dot_product_attention(*args, key_valid_mask=km, query_valid_mask=qm)

        self.assertTrue(torch.autograd.gradcheck(function, (q, k, v)))

    def test_all_queries_disabled_but_keys_exist(self):
        q, k, v = (
            _random(shape, seed=i).requires_grad_()
            for i, shape in enumerate(((1, 2, 3), (1, 4, 3), (1, 4, 2)))
        )
        c, w = scaled_dot_product_attention(
            q, k, v, query_valid_mask=torch.zeros(1, 2, dtype=torch.bool)
        )
        self.assertEqual(c.count_nonzero().item(), 0)
        self.assertEqual(w.count_nonzero().item(), 0)
        (c.sum() + w.sum()).backward()
        for tensor in (q, k, v):
            self.assertEqual(tensor.grad.count_nonzero().item(), 0)

    def test_key_padding_is_removed_before_softmax(self):
        q = torch.tensor([[[1.0]]])
        k = torch.tensor([[[0.0], [1000.0], [1.0]]])
        v = torch.tensor([[[3.0], [98765.0], [6.0]]])
        mask = torch.tensor([[True, False, True]])
        context, weights = scaled_dot_product_attention(q, k, v, key_valid_mask=mask)
        short_context, short_weights = scaled_dot_product_attention(q, k[:, [0, 2]], v[:, [0, 2]])
        torch.testing.assert_close(context, short_context)
        torch.testing.assert_close(weights[:, :, [0, 2]], short_weights)
        self.assertEqual(weights[0, 0, 1].item(), 0.0)

    def test_permutation_equivariance(self):
        # when the queries and keys are reordered, the results follow the same order.
        q, k, v = (
            _random(shape, seed=i)
            for i, shape in enumerate(((1, 3, 2), (1, 4, 2), (1, 4, 5)))
        )
        km, qm = torch.tensor([[True, False, True, True]]), torch.tensor([[True, False, True]])
        c, w = scaled_dot_product_attention(q, k, v, key_valid_mask=km, query_valid_mask=qm)
        q_perm, k_perm = [2, 0, 1], [3, 1, 0, 2]
        c_perm, w_perm = scaled_dot_product_attention(
            q[:, q_perm], k[:, k_perm], v[:, k_perm],
            key_valid_mask=km[:, k_perm], query_valid_mask=qm[:, q_perm],
        )
        torch.testing.assert_close(c_perm, c[:, q_perm], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(w_perm, w[:, q_perm][:, :, k_perm], rtol=1e-12, atol=1e-12)

    def test_future_token_can_affect_first_query_noncausal(self):
        q = torch.zeros(1, 2, 1)
        k = torch.zeros_like(q)
        v = torch.tensor([[[2.0], [4.0]]])
        original, w = scaled_dot_product_attention(q, k, v)
        changed, _ = scaled_dot_product_attention(q, k, torch.tensor([[[2.0], [8.0]]]))
        torch.testing.assert_close(w, torch.full((1, 2, 2), 0.5))
        self.assertEqual(original[0, 0, 0].item(), 3.0)
        self.assertEqual(changed[0, 0, 0].item(), 5.0)

    def test_low_precision_widened_accumulation_and_autocast(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                # 1000*1000 is beyond the FP16 range; doing the multiplication in FP32 prevents the overflow.
                q = torch.tensor([[[1000.0, 1000.0]]], dtype=dtype)
                k = torch.tensor([[[1000.0, 1000.0], [1000.0, 1000.0]]], dtype=dtype)
                v = torch.tensor([[[1.0, 9.0], [3.0, 5.0]]], dtype=dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    c, w = scaled_dot_product_attention(q, k, v)
                self.assertEqual(c.dtype, dtype)
                self.assertEqual(w.dtype, dtype)
                torch.testing.assert_close(c, torch.tensor([[[2.0, 7.0]]], dtype=dtype))
                torch.testing.assert_close(w, torch.tensor([[[0.5, 0.5]]], dtype=dtype))

                q = _random((1, 3, 4), seed=1, dtype=torch.float32).to(dtype).requires_grad_()
                k = _random((1, 4, 4), seed=2, dtype=torch.float32).to(dtype).requires_grad_()
                v = _random((1, 4, 2), seed=3, dtype=torch.float32).to(dtype).requires_grad_()
                c, w = scaled_dot_product_attention(q, k, v)
                c_ref, w_ref = scaled_dot_product_attention(q.float(), k.float(), v.float())
                torch.testing.assert_close(c, c_ref.to(dtype))
                torch.testing.assert_close(w, w_ref.to(dtype))
                c.sum().backward()
                for tensor in (q, k, v):
                    self.assertTrue(torch.isfinite(tensor.grad).all().item())

    def test_bad_qkv_and_masks(self):
        q = torch.ones(2, 3, 4)
        k = torch.ones(2, 5, 4)
        v = torch.ones(2, 5, 6)
        for bad in (
            q[0], q[:, :0], torch.ones(1, 3, 4), torch.ones(2, 3, 5),
            q.to_sparse(), torch.full_like(q, math.inf), torch.empty(q.shape, device="meta"),
        ):
            with self.subTest(q_shape=bad.shape, layout=bad.layout, device=bad.device):
                with self.assertRaises(ValueError):
                    scaled_dot_product_attention(bad, k, v)
        for bad in (q.long(), q.double(), [1]):
            with self.assertRaises(TypeError):
                scaled_dot_product_attention(bad, k, v)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(q, k[:, :4], v)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(q, k, v, key_valid_mask=torch.ones(2, 3, dtype=torch.bool))
        with self.assertRaises(TypeError):
            scaled_dot_product_attention(q, k, v, key_valid_mask=torch.ones(2, 5))
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(q, k, v, query_valid_mask=torch.ones(2, 5, dtype=torch.bool))
        with self.assertRaises(TypeError):
            scaled_dot_product_attention(q, k, v, query_valid_mask=[[True]])
        with self.assertRaisesRegex(ValueError, "at least one valid key"):
            scaled_dot_product_attention(
                q, k, v, key_valid_mask=torch.tensor([[True] * 5, [False] * 5]),
                query_valid_mask=torch.zeros(2, 3, dtype=torch.bool),
            )

    def test_finite_inputs_but_arithmetic_overflows(self):
        q = torch.full((1, 1, 2), 1e20)
        k = torch.full((1, 2, 2), 1e20)
        v = torch.ones(1, 2, 1)
        with self.assertRaisesRegex(ValueError, "dot products"):
            scaled_dot_product_attention(q, k, v)
        # each single score is valid, but subtracting the largest score overflows.
        q = torch.ones(1, 1, 1)
        k = torch.tensor([[[3e38], [-3e38]]])
        with self.assertRaisesRegex(ValueError, "shifted valid"):
            scaled_dot_product_attention(q, k, v)


class QKVProjectionTests(unittest.TestCase):
    def test_parameter_shapes_parameter_count_and_bias(self):
        for use_bias in (False, True):
            model = QKVProjection(7, 5, 3, bias=use_bias)
            params = (model.q_weight, model.k_weight, model.v_weight)
            self.assertEqual([p.shape for p in params], [(5, 7), (5, 7), (3, 7)])
            self.assertEqual(sum(p.numel() for p in model.parameters()), 7 * 13 + int(use_bias) * 13)
            for name in ("q", "k", "v"):
                bias = getattr(model, f"{name}_bias")
                if use_bias:
                    self.assertEqual(bias.count_nonzero().item(), 0)
                else:
                    self.assertIsNone(bias)
            x = _random((2, 4, 7), dtype=torch.float32)
            q, k, v = model(x)
            self.assertEqual((q.shape, k.shape, v.shape), ((2, 4, 5), (2, 4, 5), (2, 4, 3)))

    def test_default_value_dim_and_local_rng(self):
        before = torch.random.get_rng_state().clone()
        a = QKVProjection(3, 2, seed=5)
        b = QKVProjection(3, 2, seed=5)
        other = QKVProjection(3, 2, seed=6)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(a.value_dim, 2)
        for name in ("q_weight", "k_weight", "v_weight"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))
            self.assertFalse(torch.equal(getattr(a, name), getattr(other, name)))
        self.assertFalse(torch.equal(a.q_weight, a.k_weight))

    def test_manual_projection_and_bias(self):
        model = QKVProjection(2, 1, 1, bias=True, dtype=torch.float64)
        with torch.no_grad():
            model.q_weight.copy_(torch.tensor([[1.0, 2.0]], dtype=torch.float64))
            model.k_weight.copy_(torch.tensor([[0.0, 3.0]], dtype=torch.float64))
            model.v_weight.copy_(torch.tensor([[-1.0, 1.0]], dtype=torch.float64))
            model.q_bias.fill_(4.0)
            model.k_bias.fill_(-2.0)
            model.v_bias.fill_(0.5)
        x = torch.tensor([[[2.0, 5.0], [3.0, 1.0]]], dtype=torch.float64)
        q, k, v = model(x)
        for actual, expected in zip((q, k, v), ([16.0, 9.0], [13.0, 1.0], [3.5, -1.5])):
            torch.testing.assert_close(actual.flatten(), torch.tensor(expected, dtype=x.dtype))

    def test_reference_f_linear_forward_backward_and_gradcheck(self):
        model = QKVProjection(4, 3, 2, bias=True, dtype=torch.float64)
        x = _random((2, 3, 4)).requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        ref_params = [
            (getattr(model, f"{name}_weight").detach().clone().requires_grad_(),
             getattr(model, f"{name}_bias").detach().clone().requires_grad_())
            for name in ("q", "k", "v")
        ]
        actual = model(x)
        expected = [F.linear(x_ref, w, b) for w, b in ref_params]
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target, rtol=1e-12, atol=1e-12)
        sum(t.square().sum() for t in actual).backward()
        sum(t.square().sum() for t in expected).backward()
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-12, atol=1e-12)
        for name, (rw, rb) in zip(("q", "k", "v"), ref_params):
            for value, target in (
                (getattr(model, f"{name}_weight").grad, rw.grad),
                (getattr(model, f"{name}_bias").grad, rb.grad),
            ):
                self.assertTrue(torch.isfinite(value).all().item())
                torch.testing.assert_close(value, target, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(model, (x,)))

    def test_projection_attention_end_to_end_disabled_gradients(self):
        model = QKVProjection(4, 3, 5, bias=True, dtype=torch.float64)
        x = _random((2, 3, 4)).requires_grad_()
        loss_rows = torch.tensor([[True, False, True], [True, True, False]])
        c, w = scaled_dot_product_attention(*model(x), query_valid_mask=loss_rows)

        # only the masked rows are read, so they contribute to no parameter's gradients.
        loss = c[~loss_rows].sum() + w[~loss_rows].sum()
        loss.backward()
        self.assertEqual(x.grad.count_nonzero().item(), 0)
        for p in model.parameters():
            self.assertEqual(p.grad.count_nonzero().item(), 0)

        model.zero_grad(set_to_none=True)
        x.grad = None
        c, _ = scaled_dot_product_attention(
            *model(x), key_valid_mask=loss_rows, query_valid_mask=loss_rows,
        )
        c.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue((x.grad[~loss_rows] == 0).all().item())
        self.assertGreater(x.grad[loss_rows].abs().sum().item(), 0.0)
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_low_precision_projection_and_overflow(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = QKVProjection(5, 4, 2, bias=True, dtype=dtype)
                x = _random((2, 3, 5), dtype=torch.float32).to(dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    values = model(x)
                for name, result in zip(("q", "k", "v"), values):
                    weight = getattr(model, f"{name}_weight")
                    intercept = getattr(model, f"{name}_bias")
                    ref = F.linear(x.float(), weight.float(), intercept.float())
                    self.assertEqual(result.dtype, dtype)
                    torch.testing.assert_close(result, ref.to(dtype))
        model = QKVProjection(2, 1, dtype=torch.float16)
        with torch.no_grad():
            model.q_weight.fill_(1000)
        with self.assertRaisesRegex(ValueError, "q projection output"):
            model(torch.full((1, 1, 2), 1000, dtype=torch.float16))

    def test_invalid_config_and_inputs(self):
        for args in ((0, 4), (4, -1), (4, 3, 0), (True, 2), (4, 2.0)):
            with self.assertRaises(ValueError):
                QKVProjection(*args)
        for kwargs in (
            {"seed": -1}, {"seed": True}, {"bias": 1},
            {"dtype": torch.long}, {"device": "meta"},
        ):
            with self.assertRaises(ValueError):
                QKVProjection(4, 2, **kwargs)
        model = QKVProjection(4, 2)
        for bad in (torch.ones(2, 4), torch.ones(1, 0, 4), torch.ones(1, 3, 5)):
            with self.assertRaises(ValueError):
                model(bad)
        for bad in (torch.ones(1, 3, 4).long(), torch.ones(1, 3, 4).double()):
            with self.assertRaises(TypeError):
                model(bad)
        with torch.no_grad():
            model.q_weight[0, 0] = math.nan
        with self.assertRaisesRegex(ValueError, "q_weight"):
            model(torch.ones(1, 3, 4))


if __name__ == "__main__":
    unittest.main()
