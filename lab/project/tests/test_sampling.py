"""CH30 tests: hand computation, the input contract, and the historical path's consistency."""
import math
import unittest

import torch

from arabic_llm.packed_generation import _next_token
from arabic_llm.sampling import SamplingConfig, sample_token, token_distribution


class TestSampling(unittest.TestCase):
    def probs(self, row, config, *, pad=0, bos=1):
        if not isinstance(row, torch.Tensor):
            row = torch.tensor(row, dtype=torch.float64)
        p = token_distribution(row, config, pad_id=pad, bos_id=bos)
        self.assertEqual(p.dtype, torch.float64)
        self.assertEqual(p.device.type, "cpu")
        self.assertEqual(p.shape, row.shape)
        self.assertTrue(torch.isfinite(p).all().item())
        self.assertTrue((p >= 0).all().item())
        self.assertAlmostEqual(p.sum().item(), 1.0, places=14)
        self.assertEqual(p[pad].item(), 0.0)
        self.assertEqual(p[bos].item(), 0.0)
        return p

    def test_config(self):
        c = SamplingConfig(1, 2, 1)
        self.assertEqual((c.temperature, c.top_k, c.top_p), (1.0, 2, 1.0))
        self.assertIs(type(c.temperature), float)
        self.assertIs(type(c.top_p), float)
        self.assertEqual(SamplingConfig(), SamplingConfig(0, None, 1))
        with self.assertRaises(AttributeError):
            c.temperature = 2.0

    def test_invalid_temperature(self):
        for t in (True, "0", None, complex(1), -1.0, math.inf, -math.inf, math.nan, 10**400):
            with self.subTest(t=t), self.assertRaises((TypeError, ValueError)):
                SamplingConfig(temperature=t)

    def test_invalid_top_k_p(self):
        for k in (0, -1, True, 1.0, "2"):
            with self.subTest(k=k), self.assertRaises((TypeError, ValueError)):
                SamplingConfig(top_k=k)
        for p in (0, -1, 1.1, True, "0.5", None, math.nan, math.inf, 10**400):
            with self.subTest(p=p), self.assertRaises((TypeError, ValueError)):
                SamplingConfig(top_p=p)
        with self.assertRaisesRegex(ValueError, "top_k"):
            self.probs([0, 1, 2, 3], SamplingConfig(top_k=3))

    def test_greedy_masks_and_ties_and_filters(self):
        p = self.probs([100, 200, 5, 5, -2], SamplingConfig(0, 1, 0.0001))
        self.assertEqual(p.tolist(), [0, 0, 1, 0, 0])
        p = self.probs([5, 5, 100, 100, -2], SamplingConfig(0), pad=2, bos=3)
        self.assertEqual(p.tolist(), [1, 0, 0, 0, 0])

    def test_temperature_distribution_manual(self):
        row = [100, 999, math.log(4), 0]
        for temp, odds in ((0.5, 16.0), (1.0, 4.0), (2.0, 2.0)):
            with self.subTest(temp=temp):
                p = self.probs(row, SamplingConfig(temp))
                self.assertAlmostEqual(p[2].item(), odds / (1 + odds), places=14)
                self.assertAlmostEqual(p[3].item(), 1 / (1 + odds), places=14)

    def test_top_k_stable_cross_boundary_and_eos_allowed(self):
        # IDs 2, 3 and 4 tie; k=2 keeps the two smaller IDs.
        p = self.probs([50, 50, 9, 9, 9, 2], SamplingConfig(1.0, 2))
        self.assertEqual(p.tolist(), [0, 0, 0.5, 0.5, 0, 0])
        p = self.probs([50, 50, 9, 8, 7], SamplingConfig(1.0, 1))
        self.assertEqual(p.tolist(), [0, 0, 1, 0, 0])
        # the contract leaves out PAD/BOS only; ID=2 (the small EOS) is kept.

    def test_nucleus_crossing_token(self):
        # the first two classes take 0.7 of the mass; p=0.6 includes them both.
        row = [90, 91] + [math.log(x) for x in (0.4, 0.3, 0.2, 0.1)]
        p = self.probs(row, SamplingConfig(1, None, 0.6))
        self.assertTrue(torch.allclose(
            p, torch.tensor([0, 0, 4/7, 3/7, 0, 0], dtype=torch.float64),
            atol=1e-15, rtol=0))
        p = self.probs(row, SamplingConfig(1, None, 0.01))
        self.assertEqual(p.tolist(), [0, 0, 1, 0, 0, 0])

    def test_nucleus_ties_exact_boundary(self):
        row = [10, 10, 0, 0, 0, 0]
        p = self.probs(row, SamplingConfig(1, None, 0.5))
        self.assertEqual(p.tolist(), [0, 0, 0.5, 0.5, 0, 0])
        p = self.probs(row, SamplingConfig(1, None, math.nextafter(0.5, 1.0)))
        expected = torch.tensor([0, 0, 1/3, 1/3, 1/3, 0], dtype=torch.float64)
        self.assertTrue(torch.equal(p, expected))

    def test_top_k_then_top_p_over_renormalized_support(self):
        row = [90, 91] + [math.log(x) for x in (0.4, 0.3, 0.2, 0.1)]
        # p=0.5 is enough for one token after normalizing the top-k support; not before normalization.
        p = self.probs(row, SamplingConfig(1, 2, 0.5))
        self.assertEqual(p.tolist(), [0, 0, 1, 0, 0, 0])
        p = self.probs(row, SamplingConfig(1, 2, 0.6))
        self.assertTrue(torch.allclose(
            p, torch.tensor([0, 0, 4/7, 3/7, 0, 0], dtype=torch.float64),
            atol=1e-15, rtol=0))

    def test_p_one_no_additional_filter(self):
        row = torch.tensor([222, 111, 1, 7, 7, -5, 0], dtype=torch.float32)
        ref = row.to(torch.float64)
        ref[:2] = -torch.inf
        for temp in (0.7, 1.0, 9.0):
            self.assertTrue(torch.equal(self.probs(row, SamplingConfig(temp, None, 1)),
                                         torch.softmax((ref-ref.max())/temp, dim=-1)))

    def test_one_allowed_token_and_underflow(self):
        p = self.probs([100, 100, -1], SamplingConfig(0.01, None, 1e-100))
        self.assertEqual(p.tolist(), [0, 0, 1])
        p = self.probs([0, 0, 1e6, -1e6, -1e6], SamplingConfig(5e-324, None, 0.99))
        self.assertEqual(p.tolist(), [0, 0, 1, 0, 0])

    def test_extreme_fp64_overflow_recovery(self):
        # (−M − M) / M wrongly becomes −inf if subtracted without handling the overflow.
        m = torch.finfo(torch.float64).max
        p = self.probs([0, 0, m, -m, 0], SamplingConfig(m))
        expected = torch.softmax(torch.tensor([-torch.inf, -torch.inf, 0, -2, -1], dtype=torch.float64), dim=-1)
        self.assertTrue(torch.equal(p, expected))

    def test_input_immutable_and_noncontiguous_and_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            row = torch.arange(12, dtype=dtype)[::2]
            before = row.clone()
            p = self.probs(row, SamplingConfig(1, 2, 0.8))
            self.assertTrue(torch.equal(row, before))
            self.assertEqual(p[5].item(), 1.0)
        row = torch.tensor([0.0, 0.0, 1.0, 2.0], requires_grad=True)
        self.assertFalse(self.probs(row, SamplingConfig(1)).requires_grad)

    def test_invalid_logits_and_special_ids(self):
        invalid = [
            [1.0, 2.0, 3.0],
            torch.tensor([1, 2, 3]),
            torch.tensor([True, False, True]),
            torch.tensor([1+2j, 2+0j, 3+0j]),
            torch.empty(0),
            torch.zeros(2),
            torch.zeros(1, 6),
            torch.zeros(6, device="meta"),
            torch.tensor([0.0, math.inf, 1.0]),
            torch.tensor([math.nan, 1.0, 2.0]),
            torch.tensor([0.0, 1.0, -math.inf]),
            torch.sparse_coo_tensor([[1]], [7.0], size=(4,)),
        ]
        for row in invalid:
            with self.subTest(row=repr(row)[:80]), self.assertRaises((ValueError, TypeError)):
                token_distribution(row, SamplingConfig(1), pad_id=0, bos_id=1)
        row = torch.zeros(3)
        for pad, bos in ((0, 0), (-1, 0), (0, 3), (True, 0), (0, 1.0)):
            with self.subTest(pad=pad, bos=bos), self.assertRaises(ValueError):
                token_distribution(row, SamplingConfig(), pad_id=pad, bos_id=bos)
        with self.assertRaises(TypeError):
            token_distribution(row, {}, pad_id=0, bos_id=1)

    def test_legacy_exact_sample_and_local_generator_state(self):
        row = torch.tensor([100, 100, 2, 2, -5, 0, -1], dtype=torch.float32)
        global_state = torch.get_rng_state().clone()
        for temperature in (0, 0.1, 1, 10):
            for k in (None, 1, 3, 5):
                old_gen = torch.Generator().manual_seed(713)
                new_gen = torch.Generator().manual_seed(713)
                for _ in range(15):
                    actual = sample_token(row, SamplingConfig(temperature, k),
                                          generator=new_gen, pad_id=0, bos_id=1)
                    expected = _next_token(row, temperature=temperature, top_k=k,
                                           generator=old_gen, pad_id=0, bos_id=1)
                    self.assertEqual(actual, expected)
                self.assertTrue(torch.equal(new_gen.get_state(), old_gen.get_state()))
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))

    def test_nucleus_sampling_fixed_seed_and_support(self):
        row = torch.tensor([99, 99, 0, 0, 0, 0], dtype=torch.float64)
        config = SamplingConfig(1, None, 0.5)
        g = torch.Generator().manual_seed(55)
        h = torch.Generator().manual_seed(55)
        def draw(gen):
            return [sample_token(row, config, generator=gen, pad_id=0, bos_id=1)
                    for _ in range(50)]
        first = draw(g)
        self.assertEqual(first, draw(h))
        self.assertEqual(set(first), {2, 3})
        with self.assertRaisesRegex(ValueError, "generator"):
            sample_token(row, config, generator=None, pad_id=0, bos_id=1)


if __name__ == "__main__":
    unittest.main()
