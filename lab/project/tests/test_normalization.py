"""Tests of layer normalization: the equation, the axes, the gradients and the numeric precision."""
import unittest

import torch

from arabic_llm.normalization import LayerNorm


class LayerNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._original_threads)

    @staticmethod
    def _random(shape, *, dtype=torch.float32, seed=2026):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=rng, dtype=dtype)

    def _parity(self, dtype, *, params_dtype=None, rtol=1e-5, atol=1e-6):
        if params_dtype is None:
            params_dtype = dtype
        d = 7
        base_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        x = self._random((2, 3, d), dtype=base_dtype).to(dtype).requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        w = torch.linspace(0.3, 1.7, d, dtype=params_dtype)
        b = torch.linspace(-0.8, 0.4, d, dtype=params_dtype)
        upstream = self._random(x.shape, dtype=base_dtype, seed=19).to(dtype)

        model = LayerNorm(d, eps=1e-4, dtype=params_dtype)
        reference = torch.nn.LayerNorm(d, eps=1e-4, dtype=params_dtype)
        with torch.no_grad():
            model.weight.copy_(w)
            reference.weight.copy_(w)
            model.bias.copy_(b)
            reference.bias.copy_(b)

        y = model(x)
        y_ref = reference(x_ref)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, dtype)
        torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)

        y.backward(upstream)
        y_ref.backward(upstream)
        for actual, expected in (
            (x.grad, x_ref.grad),
            (model.weight.grad, reference.weight.grad),
            (model.bias.grad, reference.bias.grad),
        ):
            self.assertTrue(torch.isfinite(actual).all().item())
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_fp32_forward_backward_reference_parity(self):
        self._parity(torch.float32)

    def test_fp64_forward_backward_reference_parity(self):
        self._parity(torch.float64, rtol=1e-11, atol=1e-12)

    def test_fp16_forward_backward_reference_parity(self):
        self._parity(torch.float16, rtol=4e-3, atol=3e-3)

    def test_bf16_forward_backward_reference_parity(self):
        self._parity(torch.bfloat16, rtol=5e-2, atol=3e-2)

    def test_fp16_with_fp32_parameters_reference_parity(self):
        self._parity(torch.float16, params_dtype=torch.float32, rtol=4e-3, atol=3e-3)

    def test_bf16_with_fp32_parameters_reference_parity(self):
        self._parity(torch.bfloat16, params_dtype=torch.float32, rtol=5e-2, atol=3e-2)

    def test_hand_calculated_population_variance(self):
        layer = LayerNorm(3, eps=0.25, affine=False, dtype=torch.float64)
        # mean=2, population variance=2/3, not sample variance=1
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        expected = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64) / (2/3 + 0.25)**0.5
        torch.testing.assert_close(layer(x), expected, rtol=1e-12, atol=1e-12)

    def test_initialization_and_parameter_budget(self):
        model = LayerNorm(64)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 128)
        self.assertTrue(torch.all(model.weight == 1).item())
        self.assertTrue(torch.all(model.bias == 0).item())
        self.assertEqual(set(model.state_dict()), {"weight", "bias"})

    def test_no_affine_parameters(self):
        model = LayerNorm(4, affine=False)
        self.assertIsNone(model.weight)
        self.assertIsNone(model.bias)
        self.assertEqual(list(model.parameters()), [])
        self.assertEqual(dict(model.state_dict()), {})

    def test_constant_vector_output_bias(self):
        model = LayerNorm(4, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([2., 3., 4., 5.], dtype=torch.float64))
            model.bias.copy_(torch.tensor([0., 1., -1., 3.], dtype=torch.float64))
        x = torch.full((2, 3, 4), 7.0, dtype=torch.float64, requires_grad=True)
        y = model(x)
        torch.testing.assert_close(y, model.bias.expand_as(y), rtol=0, atol=0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(torch.isfinite(model.weight.grad).all().item())
        self.assertTrue(torch.isfinite(model.bias.grad).all().item())

    def test_width_one_output_and_gradient(self):
        model = LayerNorm(1, dtype=torch.float64)
        x = torch.tensor([[2.0], [8.0]], dtype=torch.float64, requires_grad=True)
        y = model(x)
        torch.testing.assert_close(y, torch.zeros_like(x), rtol=0, atol=0)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x), rtol=0, atol=0)
        torch.testing.assert_close(model.weight.grad, torch.zeros(1, dtype=x.dtype), rtol=0, atol=0)
        torch.testing.assert_close(model.bias.grad, torch.tensor([2.], dtype=x.dtype), rtol=0, atol=0)

    def test_noncontiguous_arbitrary_leading_dimensions(self):
        x = self._random((3, 2, 5, 7), dtype=torch.float64).transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        model = LayerNorm(7, affine=False, dtype=torch.float64)
        reference = torch.nn.LayerNorm(7, elementwise_affine=False, dtype=torch.float64)
        torch.testing.assert_close(model(x), reference(x), rtol=1e-11, atol=1e-12)

    def test_token_independence(self):
        x = self._random((2, 3, 6))
        y = x.clone()
        y[0, 0] += self._random((6,), seed=91) * 20
        layer = LayerNorm(6)
        original, changed = layer(x), layer(y)
        self.assertFalse(torch.equal(original[0, 0], changed[0, 0]))
        self.assertTrue(torch.equal(original[0, 1:], changed[0, 1:]))
        self.assertTrue(torch.equal(original[1], changed[1]))

    def test_translation_invariance_per_vector(self):
        x = self._random((2, 3, 6), dtype=torch.float64)
        offsets = torch.tensor([[10., -15., 2.], [3., 7., -9.]], dtype=x.dtype).unsqueeze(-1)
        layer = LayerNorm(6, dtype=torch.float64)
        torch.testing.assert_close(layer(x), layer(x + offsets), rtol=1e-11, atol=1e-12)

    def test_gradcheck_fp64(self):
        model = LayerNorm(4, dtype=torch.float64)
        x = self._random((2, 2, 4), dtype=torch.float64).requires_grad_()
        # the finite differences check the input's derivative, and the parity tests also check the two parameters.
        self.assertTrue(torch.autograd.gradcheck(model, (x,), eps=1e-6, atol=1e-5, rtol=1e-3))

    def test_invalid_constructor(self):
        for d in (0, -1, 1.0, True):
            with self.subTest(d=d), self.assertRaises(ValueError):
                LayerNorm(d)
        for eps in (0, -1, float("nan"), float("inf"), True, "0.1"):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                LayerNorm(4, eps=eps)
        with self.assertRaises(ValueError):
            LayerNorm(4, affine=1)
        with self.assertRaises(ValueError):
            LayerNorm(4, dtype=torch.long)
        with self.assertRaises(ValueError):
            LayerNorm(4, device="meta")

    def test_invalid_input_shape_or_type(self):
        norm = LayerNorm(4)
        for obj in ([1., 2., 3., 4.], torch.ones(4, dtype=torch.long), torch.ones(4, dtype=torch.complex64)):
            with self.subTest(obj=obj), self.assertRaises(TypeError):
                norm(obj)
        for x in (torch.tensor(1.), torch.zeros((0, 4)), torch.zeros((2, 3)), torch.zeros((2, 0))):
            with self.subTest(shape=x.shape), self.assertRaises(ValueError):
                norm(x)
        with self.assertRaises(ValueError):
            norm(torch.zeros(4, device="meta"))
        with self.assertRaises(ValueError):
            norm(torch.zeros(4).to_sparse())

    def test_incompatible_parameter_dtype(self):
        model = LayerNorm(4, dtype=torch.float32)
        with self.assertRaises(TypeError):
            model(torch.ones((2, 4), dtype=torch.float64))
        low_param = LayerNorm(4, dtype=torch.float16)
        with self.assertRaises(TypeError):
            low_param(torch.ones((2, 4), dtype=torch.bfloat16))

    def test_nonfinite_input_and_parameter(self):
        model = LayerNorm(4)
        for bad in (float("nan"), float("inf"), -float("inf")):
            x = torch.tensor([0., 1., 2., bad])
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "x contains nonfinite"):
                model(x)
        with torch.no_grad():
            model.weight[0] = float("inf")
        with self.assertRaisesRegex(ValueError, "weight contains nonfinite"):
            model(torch.ones(4))
        with torch.no_grad():
            model.weight[0] = 1.0
            model.bias[1] = float("nan")
        with self.assertRaisesRegex(ValueError, "bias contains nonfinite"):
            model(torch.ones(4))

    def test_variance_overflow_detected(self):
        model = LayerNorm(2, affine=False)
        # finite input numbers; the squared deviation overflows in FP32.
        x = torch.tensor([1e20, -1e20], dtype=torch.float32)
        self.assertTrue(torch.isfinite(x).all().item())
        with self.assertRaisesRegex(ValueError, "variance contains nonfinite"):
            model(x)

    def test_epsilon_representation_in_statistics_dtype(self):
        x = torch.ones(4, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "eps underflow"):
            LayerNorm(4, eps=1e-50, affine=False)(x)
        with self.assertRaisesRegex(ValueError, "eps in statistics dtype"):
            LayerNorm(4, eps=1e50, affine=False)(x)
        # both can be stored in FP64, and this is a different explicit case.
        y = LayerNorm(4, eps=1e-50, affine=False, dtype=torch.float64)(x.double())
        self.assertTrue(torch.equal(y, torch.zeros_like(y)))

    def test_low_precision_output_overflow_detected(self):
        model = LayerNorm(2, dtype=torch.float32)
        with torch.no_grad():
            model.bias.fill_(100000.)
        # a finite FP32 output, but out of the FP16 range.
        with self.assertRaisesRegex(ValueError, "output contains nonfinite"):
            model(torch.tensor([1., 2.], dtype=torch.float16))


if __name__ == "__main__":
    unittest.main()
