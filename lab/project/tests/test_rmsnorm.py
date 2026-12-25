"""Chapter 12 tests: the RMSNorm equation, its gradients and the experimental isolation of normalization."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from arabic_llm.classical_checkpoint import save_classical_checkpoint
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.normalization import LayerNorm
from arabic_llm.rmsnorm import RMSNorm
from arabic_llm.rmsnorm_ablation import RMSNormAblation
from arabic_llm.tensor_batch import collate_content_ids


class RMSNormTests(unittest.TestCase):
    @staticmethod
    def _random(shape, *, dtype=torch.float32, seed=2026):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=rng, dtype=dtype)

    def _parity(self, dtype, *, params_dtype=None, rtol=1e-5, atol=1e-6):
        params_dtype = params_dtype or dtype
        base_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        d = 7
        x = self._random((2, 3, d), dtype=base_dtype).to(dtype).requires_grad_()
        x_ref = x.detach().clone().requires_grad_()
        w = torch.linspace(.3, 1.7, d, dtype=params_dtype)
        upstream = self._random(x.shape, dtype=base_dtype, seed=19).to(dtype)
        model = RMSNorm(d, eps=1e-4, dtype=params_dtype)
        reference = nn.RMSNorm(d, eps=1e-4, dtype=params_dtype)
        with torch.no_grad():
            model.weight.copy_(w)
            reference.weight.copy_(w)
        y = model(x)
        # the teaching contract returns the input's type even with a scale saved in FP32.
        y_ref = reference(x_ref).to(dtype)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, dtype)
        torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)
        y.backward(upstream)
        y_ref.backward(upstream)
        for actual, expected in ((x.grad, x_ref.grad), (model.weight.grad, reference.weight.grad)):
            self.assertTrue(torch.isfinite(actual).all().item())
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_fp64_framework_parity(self):
        self._parity(torch.float64, rtol=1e-11, atol=1e-12)

    def test_fp32_framework_parity(self):
        self._parity(torch.float32)

    def test_fp16_framework_parity(self):
        self._parity(torch.float16, rtol=.015, atol=.008)

    def test_bf16_framework_parity(self):
        self._parity(torch.bfloat16, rtol=.07, atol=.035)

    def test_fp16_mixed_weight_framework_parity(self):
        self._parity(torch.float16, params_dtype=torch.float32, rtol=.015, atol=.008)

    def test_bf16_mixed_weight_framework_parity(self):
        self._parity(torch.bfloat16, params_dtype=torch.float32, rtol=.07, atol=.035)

    def test_hand_calculated_no_centering(self):
        x = torch.tensor([1., 2., 3.], dtype=torch.float64)
        y = RMSNorm(3, eps=.25, affine=False)(x)
        expected = x / math.sqrt(14 / 3 + .25)
        torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(y.mean().item(), 0)

    def test_analytical_backward(self):
        x = self._random((2, 3, 5), dtype=torch.float64).requires_grad_()
        u = self._random(x.shape, dtype=torch.float64, seed=678)
        norm = RMSNorm(5, eps=.12, dtype=torch.float64)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(.2, 1.8, 5, dtype=torch.float64))
        y = norm(x)
        y.backward(u)
        xx = x.detach()
        w = norm.weight.detach()
        r = (xx.square().mean(-1, keepdim=True) + .12).sqrt()
        g = u * w
        expected_dx = g / r - xx * (g * xx).sum(-1, keepdim=True) / (5 * r**3)
        expected_dw = (u * xx / r).sum((0, 1))
        torch.testing.assert_close(x.grad, expected_dx, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(norm.weight.grad, expected_dw, rtol=1e-12, atol=1e-12)

    def test_gradcheck(self):
        x = self._random((2, 4), dtype=torch.float64).requires_grad_()
        norm = RMSNorm(4, eps=.1, affine=False)
        self.assertTrue(torch.autograd.gradcheck(norm, (x,)))

    def test_affine_ones_no_bias_budget(self):
        norm = RMSNorm(64)
        self.assertEqual(set(norm.state_dict()), {"weight"})
        self.assertEqual(sum(p.numel() for p in norm.parameters()), 64)
        self.assertTrue(torch.equal(norm.weight, torch.ones(64)))
        self.assertFalse(hasattr(norm, "bias"))

    def test_affine_disabled(self):
        norm = RMSNorm(64, affine=False)
        self.assertIsNone(norm.weight)
        self.assertEqual(list(norm.parameters()), [])
        self.assertEqual(dict(norm.state_dict()), {})

    def test_zero_row_and_gradient(self):
        eps = .04
        norm = RMSNorm(3, eps=eps, dtype=torch.float64)
        x = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
        y = norm(x)
        self.assertTrue(torch.equal(y, torch.zeros_like(x)))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 1 / math.sqrt(eps)))
        self.assertTrue(torch.equal(norm.weight.grad, torch.zeros(3, dtype=torch.float64)))

    def test_constant_row_not_zero(self):
        x = torch.full((4,), -3., dtype=torch.float64)
        y = RMSNorm(4, eps=.01, affine=False)(x)
        torch.testing.assert_close(y, x / math.sqrt(9.01))
        torch.testing.assert_close(LayerNorm(4, eps=.01, affine=False)(x), torch.zeros_like(x))

    def test_width_one_nonzero_value_and_gradient(self):
        x = torch.tensor([[2.], [-3.]], dtype=torch.float64, requires_grad=True)
        y = RMSNorm(1, eps=.25, affine=False)(x)
        torch.testing.assert_close(y, x / (x.square() + .25).sqrt())
        y.sum().backward()
        torch.testing.assert_close(x.grad, .25 / (x.detach().square()+.25)**1.5)

    def test_rms_matches_eps_corrected_invariant(self):
        x = self._random((2, 3, 8), dtype=torch.float64)
        eps = .03
        y = RMSNorm(8, eps=eps, affine=False)(x)
        moment = x.square().mean(-1)
        torch.testing.assert_close(y.square().mean(-1), moment / (moment + eps))

    def test_scale_eps_nonexact(self):
        x = torch.tensor([1., 2., 3.], dtype=torch.float64)
        norm = RMSNorm(3, eps=.25, affine=False)
        self.assertFalse(torch.equal(norm(x), norm(2*x)))
        expected = x / (x.square().mean() + .25/4).sqrt()
        torch.testing.assert_close(norm(2*x), expected)

    def test_broadcast_high_rank_and_noncontiguous(self):
        base = self._random((3, 2, 7, 5), dtype=torch.float64)
        x = base.transpose(0, 1).requires_grad_()
        self.assertFalse(x.is_contiguous())
        n = RMSNorm(5, dtype=torch.float64)
        y = n(x)
        self.assertEqual(y.shape, x.shape)
        torch.testing.assert_close(y, n(x.contiguous()))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_positions_do_not_interact(self):
        x = self._random((2, 3, 4), dtype=torch.float64)
        xx = x.clone()
        xx[1, 2, :] += 50.
        n = RMSNorm(4, dtype=torch.float64)
        torch.testing.assert_close(n(x)[0], n(xx)[0], rtol=0, atol=0)
        torch.testing.assert_close(n(x)[1, :2], n(xx)[1, :2], rtol=0, atol=0)

    def test_native_mixed_precision_stats_fp32(self):
        # 60000**2 overflows FP16; FP32 square is finite.
        x = torch.tensor([[60000., -60000., 30000., 1000.]], dtype=torch.float16)
        n = RMSNorm(4, dtype=torch.float16)
        xf = x.float()
        expected = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + n.eps)).half()
        self.assertTrue(torch.equal(n(x), expected))
        self.assertTrue(torch.isfinite(n(x)).all().item())

    def test_cpu_autocast_output_stays_fp32(self):
        x = self._random((2, 5))
        n = RMSNorm(5)
        y = n(x)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            yy = n(x)
        self.assertTrue(torch.equal(y, yy))
        self.assertEqual(yy.dtype, torch.float32)

    def test_does_not_delegate_to_builtin(self):
        x = torch.ones(3)
        with patch.object(nn.RMSNorm, "forward", side_effect=AssertionError("builtin called")):
            with patch.object(torch.nn.functional, "rms_norm", side_effect=AssertionError("builtin called")):
                self.assertTrue(torch.isfinite(RMSNorm(3)(x)).all().item())

    def test_bad_dimension(self):
        for value in (0, -1, True, 3., "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RMSNorm(value)

    def test_bad_eps(self):
        for value in (0., -1., float("nan"), float("inf"), True, "1e-5", 10**1000):
            with self.subTest(value=str(value)[:50]), self.assertRaises(ValueError):
                RMSNorm(4, eps=value)

    def test_bad_constructor_flags(self):
        for kwargs in ({"affine": 1}, {"dtype": torch.int32}, {"device": "meta"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RMSNorm(4, **kwargs)

    def test_invalid_input_type_dtype(self):
        n = RMSNorm(4)
        for x in ([1, 2, 3, 4], torch.ones(4, dtype=torch.int64), torch.ones(4, dtype=torch.complex64)):
            with self.subTest(x=x), self.assertRaises(TypeError):
                n(x)

    def test_invalid_input_shape(self):
        n = RMSNorm(4)
        for x in (torch.tensor(1.), torch.empty(0, 4), torch.empty(2, 3), torch.empty(3, 4, 0)):
            with self.subTest(shape=x.shape), self.assertRaises(ValueError):
                n(x)

    def test_invalid_input_layout_device(self):
        n = RMSNorm(4)
        for x in (torch.ones(4, device="meta"), torch.eye(4).to_sparse()):
            with self.subTest(layout=x.layout), self.assertRaises(ValueError):
                n(x)

    def test_nonfinite_input_rejected(self):
        n = RMSNorm(4)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "x contains nonfinite"):
                n(torch.tensor([0., 0., value, 1.]))

    def test_incompatible_weight_dtype_rejected(self):
        with self.assertRaises(TypeError):
            RMSNorm(4)(torch.ones(4, dtype=torch.float64))

    def test_invalid_weight_shape_rejected(self):
        n = RMSNorm(4)
        n.weight = nn.Parameter(torch.ones(1))
        with self.assertRaisesRegex(ValueError, "weight must have dense shape"):
            n(torch.ones(4))

    def test_nonfinite_weight_rejected(self):
        n = RMSNorm(4)
        with torch.no_grad():
            n.weight[2] = float("nan")
        with self.assertRaisesRegex(ValueError, "weight contains nonfinite"):
            n(torch.ones(4))

    def test_epsilon_underflows_in_statistics_dtype(self):
        with self.assertRaisesRegex(ValueError, "eps underflow"):
            RMSNorm(4, eps=1e-100)(torch.ones(4))

    def test_epsilon_overflows_in_statistics_dtype(self):
        with self.assertRaisesRegex(ValueError, "eps in statistics dtype"):
            RMSNorm(4, eps=1e100)(torch.ones(4))

    def test_square_overflow_rejected(self):
        with self.assertRaisesRegex(ValueError, "mean square contains nonfinite"):
            RMSNorm(3)(torch.tensor([1e20, 0., 0.]))

    def test_output_cast_overflow_rejected(self):
        norm = RMSNorm(4, dtype=torch.float32)
        with torch.no_grad():
            norm.weight.fill_(65000.)
        with self.assertRaisesRegex(ValueError, "output contains nonfinite"):
            norm(torch.tensor([1., 0., 0., 0.], dtype=torch.float16))


class RMSNormAblationTests(unittest.TestCase):
    @staticmethod
    def _tiny_config():
        return ClassicalConfig(vocab_size=259, max_context=8, embedding_dim=12,
                               num_heads=3, hidden_dim=24, num_layers=1, pad_id=256)

    def test_only_normalizations_replaced(self):
        config = ClassicalConfig()
        original = ClassicalDecoderLM(config, seed=101)
        ablation = RMSNormAblation(config, seed=101)
        classic_params = dict(original.named_parameters())
        rms_params = dict(ablation.named_parameters())
        missing = {f"blocks.{i}.norm{j}.bias" for i in range(config.num_layers) for j in (1, 2)}
        missing.add("final_norm.bias")
        self.assertEqual(set(classic_params) - set(rms_params), missing)
        self.assertFalse(set(rms_params) - set(classic_params))
        for name, param in rms_params.items():
            with self.subTest(name=name):
                self.assertTrue(torch.equal(param, classic_params[name]))
                self.assertIsNot(param, classic_params[name])
        self.assertIsInstance(original.final_norm, LayerNorm)
        self.assertIsInstance(ablation.final_norm, RMSNorm)
        for block in ablation.blocks:
            self.assertIsInstance(block.norm1, RMSNorm)
            self.assertIsInstance(block.norm2, RMSNorm)
            self.assertEqual(block.norm1.eps, 1e-5)
            self.assertEqual(block.norm2.eps, 1e-5)
        self.assertEqual(ablation.final_norm.eps, 1e-5)

    def test_parameter_budgets(self):
        for config in (ClassicalConfig(), self._tiny_config()):
            with self.subTest(config=config):
                model = RMSNormAblation(config)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 model.expected_parameter_count)
                self.assertEqual(config.expected_parameter_count - model.expected_parameter_count,
                                 (2 * config.num_layers + 1) * config.embedding_dim)
        self.assertEqual(RMSNormAblation(ClassicalConfig()).expected_parameter_count, 205760)

    def test_global_rng_not_changed(self):
        before = torch.random.get_rng_state().clone()
        RMSNormAblation(self._tiny_config(), seed=2026)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_shapes_and_zero_padding(self):
        model = RMSNormAblation(self._tiny_config())
        ids = torch.tensor([[2, 3, 256, 256], [2, 1, 3, 5]])
        y = model(ids, valid_mask=ids.ne(256))
        self.assertEqual(tuple(y.shape), (2, 4, 259))
        self.assertTrue(torch.isfinite(y).all().item())
        self.assertTrue(torch.equal(y[0, 2:], torch.zeros_like(y[0, 2:])))
        y.sum().backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())

    def test_all_pad_finite_zero(self):
        model = RMSNormAblation(self._tiny_config())
        ids = torch.full((2, 5), 256, dtype=torch.long)
        y = model(ids)
        self.assertTrue(torch.equal(y, torch.zeros_like(y)))

    def test_future_does_not_change_prefix(self):
        model = RMSNormAblation(self._tiny_config(), dtype=torch.float64)
        x = torch.tensor([[1, 2, 3, 4, 5]])
        xx = torch.tensor([[1, 2, 3, 6, 7]])
        torch.testing.assert_close(model(x)[:, :3], model(xx)[:, :3], rtol=0, atol=0)

    def test_optimizer_step_via_previous_training_contract(self):
        cfg = self._tiny_config()
        model = RMSNormAblation(cfg)
        batch = collate_content_ids([[10, 20], [45, 5, 8]],
                                    vocab_size=cfg.vocab_size, max_context=cfg.max_context)
        before = evaluate_classical(model, [batch])["mean_nll"]
        w0 = model.lm_head_weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False, fused=False)
        report = train_classical_epoch(model, [batch], optimizer, gradient_clip=1.)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertFalse(torch.equal(w0, model.lm_head_weight))
        after = evaluate_classical(model, [batch])["mean_nll"]
        self.assertTrue(math.isfinite(before) and math.isfinite(after))

    def test_old_checkpoint_layout_rejected_without_writing(self):
        model = RMSNormAblation(self._tiny_config())
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "parameter names differ"):
                save_classical_checkpoint(model, td, tokenizer_sha256="a"*64,
                                          training_config_sha256="b"*64, epoch=0,
                                          optimizer_steps=0)
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_classical_state_dict_strict_load_rejected(self):
        cfg = self._tiny_config()
        base = ClassicalDecoderLM(cfg)
        model = RMSNormAblation(cfg)
        with self.assertRaises(RuntimeError):
            model.load_state_dict(base.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
