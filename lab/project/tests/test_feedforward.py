"""CH09: GELU, FFN position independence, derivatives and reference checks."""
import io
import math
import unittest

import torch
from torch.nn import functional as F
from arabic_llm.feedforward import FeedForward, gelu


def random(shape, dtype=torch.float64, seed=17):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def exact_scalar(x):
    return x * (0.5 * math.erfc(-x / math.sqrt(2.0)))


class GeluTests(unittest.TestCase):
    def test_manual_values_and_scalar(self):
        x = torch.tensor([-2., -1., 0., 1., 2.], dtype=torch.float64)
        expected = torch.tensor([exact_scalar(v) for v in x.tolist()], dtype=x.dtype)
        torch.testing.assert_close(gelu(x), expected, atol=1e-15, rtol=1e-14)
        s = torch.tensor(0., requires_grad=True)
        y = gelu(s)
        self.assertEqual(y.shape, torch.Size([]))
        self.assertEqual(y.item(), 0.)
        y.backward()
        self.assertEqual(s.grad.item(), 0.5)

    def test_analytic_derivative(self):
        x = torch.tensor([-6., -2., -0.7, 0., .7, 2., 6.],
                         dtype=torch.float64, requires_grad=True)
        grad = torch.autograd.grad(gelu(x).sum(), x)[0]
        expected = torch.tensor([
            0.5 * math.erfc(-v / math.sqrt(2.0))
            + v * math.exp(-v*v/2.0) / math.sqrt(2.0*math.pi)
            for v in x.tolist()
        ], dtype=x.dtype)
        torch.testing.assert_close(grad, expected, atol=1e-14, rtol=1e-12)

    def test_reference_forward_backward(self):
        for dtype in (torch.float32, torch.float64):
            for approximate in ("none", "tanh"):
                with self.subTest(dtype=dtype, approximate=approximate):
                    x = torch.linspace(-8, 8, 501, dtype=dtype, requires_grad=True)
                    xr = x.detach().clone().requires_grad_()
                    dy = random(x.shape, dtype)
                    y, yr = gelu(x, approximate=approximate), F.gelu(xr, approximate=approximate)
                    grad = torch.autograd.grad(y, x, dy)[0]
                    gr = torch.autograd.grad(yr, xr, dy)[0]
                    tol = 3e-6 if dtype == torch.float32 else 1e-12
                    torch.testing.assert_close(y, yr, atol=tol, rtol=tol)
                    torch.testing.assert_close(grad, gr, atol=tol, rtol=tol)

    def test_gradcheck(self):
        for ap in ("none", "tanh"):
            x = random((2, 3, 4)).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(
                lambda x: gelu(x, approximate=ap), (x,), eps=1e-6, atol=1e-6, rtol=1e-5
            ))

    def test_exact_negative_tail(self):
        # erfc keeps the small negative end, where 1+erf may vanish.
        x = torch.tensor([-8., -10.], dtype=torch.float64)
        y = gelu(x)
        self.assertTrue((y < 0).all().item())
        expected = torch.tensor([exact_scalar(v) for v in x.tolist()], dtype=x.dtype)
        torch.testing.assert_close(y, expected, atol=0, rtol=1e-13)

    def test_tanh_is_approximation(self):
        x = torch.tensor([-2., -1., 1., 2.], dtype=torch.float64)
        error = (gelu(x)-gelu(x, approximate="tanh")).abs().max().item()
        self.assertGreater(error, 1e-5)
        self.assertLess(error, 1e-3)

    def test_extreme_finite_values(self):
        for dtype in (torch.float32, torch.float64):
            for ap in ("none", "tanh"):
                bound = torch.finfo(dtype).max
                x = torch.tensor([-bound, bound], dtype=dtype, requires_grad=True)
                y = gelu(x, approximate=ap)
                y.sum().backward()
                torch.testing.assert_close(y, torch.tensor([0., bound], dtype=dtype),
                                           atol=0, rtol=0)
                torch.testing.assert_close(x.grad, torch.tensor([0., 1.], dtype=dtype),
                                           atol=0, rtol=0)

    def test_low_precision_widening(self):
        for dtype in (torch.float16, torch.bfloat16):
            for ap in ("none", "tanh"):
                x = random((2, 3, 4), dtype).requires_grad_()
                xr = x.detach().float().requires_grad_()
                y, yr = gelu(x, approximate=ap), gelu(xr, approximate=ap)
                self.assertEqual(y.dtype, dtype)
                torch.testing.assert_close(y, yr.to(dtype), atol=0, rtol=0)
                y.sum().backward()
                yr.sum().backward()
                torch.testing.assert_close(x.grad, xr.grad.to(dtype), atol=0, rtol=0)

    def test_autocast_explicit_precision(self):
        x = random((2, 3, 4), torch.float32)
        expected = gelu(x, approximate="tanh")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = gelu(x, approximate="tanh")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_noncontiguous_and_arbitrary_rank(self):
        x = random((2, 3, 4, 5)).transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        torch.testing.assert_close(gelu(x), gelu(x.contiguous()))
        self.assertEqual(gelu(x).shape, x.shape)

    def test_invalid_inputs(self):
        for x in (None, [], torch.ones(2, dtype=torch.long), torch.ones(2, dtype=torch.complex64)):
            with self.assertRaises(TypeError):
                gelu(x)
        for x in (torch.empty(0), torch.tensor(float("nan")), torch.tensor(float("inf")),
                  torch.ones(1, device="meta"), torch.eye(2).to_sparse()):
            with self.assertRaises(ValueError):
                gelu(x)
        for ap in ("relu", None, 1):
            with self.assertRaises(ValueError):
                gelu(torch.ones(1), approximate=ap)


class FeedForwardTests(unittest.TestCase):
    def test_shapes_count_and_bias(self):
        m = FeedForward(64, 256)
        self.assertEqual(tuple(m.up_weight.shape), (256, 64))
        self.assertEqual(tuple(m.down_weight.shape), (64, 256))
        self.assertEqual(tuple(m.up_bias.shape), (256,))
        self.assertEqual(tuple(m.down_bias.shape), (64,))
        self.assertEqual(sum(p.numel() for p in m.parameters()), 33088)
        self.assertEqual(m.up_bias.count_nonzero().item(), 0)
        self.assertEqual(m.down_bias.count_nonzero().item(), 0)
        self.assertEqual(m(random((4, 108, 64), torch.float32)).shape, (4, 108, 64))
        n = FeedForward(64, 256, bias=False)
        self.assertIsNone(n.up_bias)
        self.assertIsNone(n.down_bias)
        self.assertEqual(sum(p.numel() for p in n.parameters()), 32768)
        self.assertEqual(set(n.state_dict()), {"up_weight", "down_weight"})

    def test_manual_small(self):
        m = FeedForward(2, 3, dtype=torch.float64)
        with torch.no_grad():
            m.up_weight.copy_(torch.tensor([[1., 2.], [0., -1.], [3., 1.]], dtype=torch.float64))
            m.up_bias.copy_(torch.tensor([.25, -.5, .75], dtype=torch.float64))
            m.down_weight.copy_(torch.tensor([[1., -2., .5], [0., 1., 2.]], dtype=torch.float64))
            m.down_bias.copy_(torch.tensor([.1, -.2], dtype=torch.float64))
        x = torch.tensor([[[.5, -1.]]], dtype=torch.float64)
        a = [exact_scalar(v) for v in (-1.25, .5, 1.25)]
        expected = torch.tensor([[[a[0]-2*a[1]+.5*a[2]+.1, a[1]+2*a[2]-.2]]],
                                dtype=torch.float64)
        torch.testing.assert_close(m(x), expected, atol=1e-15, rtol=1e-14)

    def test_reference_all_parameter_gradients(self):
        for dtype in (torch.float32, torch.float64):
            for ap in ("none", "tanh"):
                for bias in (False, True):
                    with self.subTest(dtype=dtype, approximate=ap, bias=bias):
                        m = FeedForward(6, 11, bias=bias, approximate=ap, dtype=dtype)
                        if bias:
                            with torch.no_grad():
                                m.up_bias.copy_(random((11,), dtype)/3)
                                m.down_bias.copy_(random((6,), dtype)/3)
                        x = random((2, 5, 6), dtype).requires_grad_()
                        xr = x.detach().clone().requires_grad_()
                        params = dict(m.named_parameters())
                        ref = {k: p.detach().clone().requires_grad_() for k, p in params.items()}
                        mask = torch.tensor([[False, True, False, True, True], [False]*5])
                        y = m(x, valid_mask=mask)
                        u = F.linear(xr, ref["up_weight"], ref.get("up_bias"))
                        yr = F.linear(F.gelu(u, approximate=ap), ref["down_weight"], ref.get("down_bias"))
                        yr = yr.masked_fill(~mask[:, :, None], 0.)
                        dy = random(x.shape, dtype, seed=43)
                        gs = torch.autograd.grad(y, (x, *params.values()), dy)
                        gr = torch.autograd.grad(yr, (xr, *ref.values()), dy)
                        tol = 4e-6 if dtype == torch.float32 else 1e-12
                        torch.testing.assert_close(y, yr, atol=tol, rtol=tol)
                        for a, b in zip(gs, gr):
                            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
                            self.assertTrue(torch.isfinite(a).all().item())
                        self.assertEqual(gs[0][~mask].count_nonzero().item(), 0)

    def test_gradcheck(self):
        m = FeedForward(3, 5, dtype=torch.float64)
        x = random((1, 3, 3)).requires_grad_()
        mask = torch.tensor([[True, False, True]])
        self.assertTrue(torch.autograd.gradcheck(
            lambda v: m(v, valid_mask=mask), (x,),
            eps=1e-6, atol=1e-6, rtol=1e-5))

    def test_nonlinearity(self):
        m = FeedForward(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            m.up_weight.fill_(1.)
            m.down_weight.fill_(1.)
        x = torch.ones(1, 1, 1, dtype=torch.float64)
        self.assertGreater((m(2*x)-2*m(x)).abs().item(), 0.1)
        self.assertGreater((m(x)+m(-x)).abs().item(), 0.5)

    def test_padding_with_trained_bias_and_perturbation(self):
        m = FeedForward(5, 7, dtype=torch.float64)
        with torch.no_grad():
            m.up_bias.fill_(0.3)
            m.down_bias.fill_(2.0)
        x = random((3, 5, 5))
        mask = torch.tensor([[False, True, False, True, True],
                             [True, True, False, False, False], [False]*5])
        y = m(x, valid_mask=mask)
        self.assertEqual(y[~mask].count_nonzero().item(), 0)
        self.assertGreater(m(x)[~mask].abs().max().item(), 0.)
        changed = x.clone()
        changed[~mask] += 100
        torch.testing.assert_close(m(changed, valid_mask=mask), y, atol=0, rtol=0)

    def test_all_padding_backward(self):
        m = FeedForward(4, 8, dtype=torch.float64)
        with torch.no_grad():
            m.down_bias.fill_(3.)
        x = random((2, 5, 4)).requires_grad_()
        y = m(x, valid_mask=torch.zeros(2, 5, dtype=torch.bool))
        self.assertEqual(y.count_nonzero().item(), 0)
        y.sum().backward()
        for tensor in (x, *m.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertEqual(tensor.grad.count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(tensor.grad).all().item())

    def test_all_true_mask(self):
        m = FeedForward(5, 7, dtype=torch.float64)
        x = random((3, 6, 5))
        torch.testing.assert_close(m(x, valid_mask=torch.ones(3, 6, dtype=torch.bool)),
                                   m(x), atol=0, rtol=0)

    def test_independent_positions(self):
        m = FeedForward(5, 7, dtype=torch.float64)
        x = random((3, 6, 5))
        changed = x.clone()
        changed[0, 2:] += 9
        changed[1:] -= 13
        y, yt = m(x), m(changed)
        torch.testing.assert_close(y[0, :2], yt[0, :2], atol=0, rtol=0)
        self.assertGreater((y[0, 2:]-yt[0, 2:]).abs().max().item(), 1e-6)

    def test_prefix_isolated_gradients(self):
        m = FeedForward(5, 7, dtype=torch.float64)
        x = random((2, 6, 5)).requires_grad_()
        m(x)[0, 2].sum().backward()
        self.assertEqual(x.grad[0, :2].count_nonzero().item(), 0)
        self.assertEqual(x.grad[0, 3:].count_nonzero().item(), 0)
        self.assertEqual(x.grad[1].count_nonzero().item(), 0)
        self.assertGreater(x.grad[0, 2].abs().max().item(), 0.)

    def test_permutation_and_prefix_equivariance(self):
        m = FeedForward(5, 7, dtype=torch.float64)
        x = random((2, 6, 5))
        idx = torch.tensor([3, 0, 5, 1, 2, 4])
        mask = torch.tensor([[True, False, True, True, False, True],
                             [False, True, True, False, True, True]])
        y = m(x, valid_mask=mask)
        torch.testing.assert_close(m(x[:, idx], valid_mask=mask[:, idx]), y[:, idx])
        torch.testing.assert_close(m(x[:, :3], valid_mask=mask[:, :3]), y[:, :3])

    def test_deterministic_local_rng_and_initialization(self):
        state = torch.random.get_rng_state().clone()
        m = FeedForward(5, 7, seed=2026, dtype=torch.float64)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        same = FeedForward(5, 7, seed=2026, dtype=torch.float64)
        different = FeedForward(5, 7, seed=2027, dtype=torch.float64)
        for a, b in zip(m.parameters(), same.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertFalse(torch.equal(m.up_weight, different.up_weight))
        gen = torch.Generator().manual_seed(2026)
        up = torch.randn((7, 5), dtype=torch.float64, generator=gen) * (1/math.sqrt(5))
        down = torch.randn((5, 7), dtype=torch.float64, generator=gen) * (1/math.sqrt(7))
        torch.testing.assert_close(m.up_weight, up, atol=0, rtol=0)
        torch.testing.assert_close(m.down_weight, down, atol=0, rtol=0)

    def test_serialization(self):
        m = FeedForward(4, 9, approximate="tanh", dtype=torch.float64)
        x = random((3, 5, 4))
        stream = io.BytesIO()
        torch.save(m.state_dict(), stream)
        stream.seek(0)
        restored = FeedForward(4, 9, approximate="tanh", dtype=torch.float64, seed=7)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(restored(x), m(x), atol=0, rtol=0)

    def test_low_precision_whole_ffn_widening(self):
        for dtype in (torch.float16, torch.bfloat16):
            m = FeedForward(4, 9, approximate="tanh", dtype=dtype)
            ref = FeedForward(4, 9, approximate="tanh")
            ref.load_state_dict(m.state_dict())
            x = random((2, 3, 4), dtype).requires_grad_()
            xr = x.detach().float().requires_grad_()
            mask = torch.tensor([[True, False, True], [False, True, True]])
            y, yr = m(x, valid_mask=mask), ref(xr, valid_mask=mask)
            self.assertEqual(y.dtype, dtype)
            torch.testing.assert_close(y, yr.to(dtype), atol=0, rtol=0)
            y.sum().backward()
            yr.sum().backward()
            torch.testing.assert_close(x.grad, xr.grad.to(dtype), atol=0, rtol=0)
            for p, pr in zip(m.parameters(), ref.parameters()):
                self.assertTrue(torch.isfinite(p.grad).all().item())
                torch.testing.assert_close(p.grad, pr.grad.to(dtype), atol=0, rtol=0)

    def test_autocast(self):
        m = FeedForward(4, 9, dtype=torch.float32)
        x = random((2, 3, 4), torch.float32)
        expected = m(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = m(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_noncontiguous_and_singleton(self):
        m = FeedForward(4, 9, dtype=torch.float64)
        x = random((2, 4, 5)).transpose(1, 2)
        self.assertFalse(x.is_contiguous())
        torch.testing.assert_close(m(x), m(x.contiguous()))
        self.assertEqual(m(x[:1, :1]).shape, (1, 1, 4))

    def test_invalid_configuration(self):
        for d, f, kwargs in ((0, 7, {}), (5, 0, {}), (True, 7, {}),
                             (5, 3.5, {}), (5, 7, {"bias": 1}),
                             (5, 7, {"seed": -1}), (5, 7, {"seed": True}),
                             (5, 7, {"seed": 2**63}), (5, 7, {"approximate": "relu"}),
                             (5, 7, {"dtype": torch.long}), (5, 7, {"device": "meta"})):
            with self.assertRaises(ValueError):
                FeedForward(d, f, **kwargs)

    def test_invalid_input_and_mask(self):
        m = FeedForward(5, 7)
        for x in (torch.ones(2, 5), torch.ones(2, 0, 5), torch.ones(2, 3, 7)):
            with self.assertRaises(ValueError):
                m(x)
        for x in (None, torch.ones(2, 3, 5, dtype=torch.long),
                  torch.ones(2, 3, 5, dtype=torch.float64)):
            with self.assertRaises(TypeError):
                m(x)
        x = torch.ones(2, 3, 5)
        with self.assertRaises(TypeError):
            m(x, valid_mask=torch.ones(2, 3))
        with self.assertRaises(ValueError):
            m(x, valid_mask=torch.ones(2, 4, dtype=torch.bool))
        x[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            m(x, valid_mask=torch.zeros(2, 3, dtype=torch.bool))

    def test_invalid_parameters(self):
        m = FeedForward(5, 7)
        x = torch.ones(2, 3, 5)
        with torch.no_grad():
            m.down_weight[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "down_weight"):
            m(x)

    def test_projection_overflow(self):
        m = FeedForward(1, 1, bias=False)
        x = torch.full((1, 1, 1), 1e30)
        with torch.no_grad():
            m.up_weight.fill_(1e30)
        with self.assertRaisesRegex(ValueError, "up projection"):
            m(x)
        with torch.no_grad():
            m.up_weight.fill_(1.)
            m.down_weight.fill_(1e30)
        with self.assertRaisesRegex(ValueError, "down projection"):
            m(x)

    def test_output_cast_overflow_and_mask(self):
        m = FeedForward(1, 1, bias=False, dtype=torch.float16)
        with torch.no_grad():
            m.up_weight.fill_(200)
            m.down_weight.fill_(2)
        x = torch.full((1, 1, 1), 200, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "returned FFN output"):
            m(x)
        y = m(x, valid_mask=torch.zeros(1, 1, dtype=torch.bool))
        self.assertEqual(y.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
