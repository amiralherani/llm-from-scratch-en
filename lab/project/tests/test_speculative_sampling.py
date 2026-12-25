"""CH33: acceptance and correction of the probability, not just an experimental test of the distribution's accuracy."""
from fractions import Fraction
import itertools
from unittest import TestCase

import torch

from arabic_llm.sampling import SamplingConfig, token_distribution
from arabic_llm.speculative_sampling import (
    acceptance_probability, correction_distribution, draw_distribution,
)


def dist(values):
    return torch.tensor(values, dtype=torch.float64)


class SpeculativeProbabilityTests(TestCase):
    def test_ratio_and_cap_and_zero_target(self):
        p, q = dist([0.5, 0.5, 0.]), dist([0.25, 0.5, 0.25])
        self.assertEqual(acceptance_probability(p, q, 0), 1.)
        self.assertEqual(acceptance_probability(p, q, 1), 1.)
        self.assertEqual(acceptance_probability(p, q, 2), 0.)
        self.assertEqual(acceptance_probability(q, p, 0), 0.5)

    def test_zero_draft_probability_cannot_propose(self):
        with self.assertRaisesRegex(ValueError, "no draft"):
            acceptance_probability(dist([0.5,0.5]), dist([0.,1.]), 0)

    def test_correction_is_positive_residual(self):
        p, q = dist([0.5,0.125,0.375]), dist([0.125,0.75,0.125])
        torch.testing.assert_close(correction_distribution(p,q), dist([0.6,0.,0.4]),
                                   atol=0., rtol=0.)

    def test_equal_distributions_all_accept_and_no_residual(self):
        p = dist([0.5,0.,0.5])
        self.assertEqual(acceptance_probability(p,p,0), 1.)
        self.assertEqual(acceptance_probability(p,p,2), 1.)
        with self.assertRaisesRegex(ValueError, "no positive residual"):
            correction_distribution(p,p)

    def test_disjoint_support(self):
        p, q = dist([0.,0.,1.]), dist([0.25,0.75,0.])
        self.assertEqual(acceptance_probability(p,q,0), 0.)
        self.assertEqual(acceptance_probability(p,q,1), 0.)
        torch.testing.assert_close(correction_distribution(p,q),p,atol=0.,rtol=0.)

    def test_tiny_draft_mass_does_not_overflow_ratio(self):
        tiny = float.fromhex("0x0.0000000000001p-1022")
        p, q = dist([1.,0.]), dist([tiny,1.])
        self.assertEqual(acceptance_probability(p,q,0), 1.)
        self.assertEqual(acceptance_probability(q,p,0), tiny)

    def test_tiny_residual_does_not_overflow_normalization(self):
        tiny = float.fromhex("0x0.0000000000001p-1022")
        p, q = dist([tiny,0.,1.]), dist([0.,tiny,1.])
        torch.testing.assert_close(correction_distribution(p,q),dist([1.,0.,0.]),
                                   atol=0.,rtol=0.)

    def test_analytic_identity_via_fraction_oracle(self):
        # every pair of three-token distributions on a probability grid of 1/5, including
        # the zero cases. Fraction is independent of torch and of floating-point rounding.
        grid = [(a,b,5-a-b) for a in range(6) for b in range(6-a)]
        for pi, qi in itertools.product(grid, repeat=2):
            p_f = [Fraction(x,5) for x in pi]
            q_f = [Fraction(x,5) for x in qi]
            p, q = dist([float(x) for x in p_f]), dist([float(x) for x in q_f])
            accepted = torch.zeros(3, dtype=torch.float64)
            for j in range(3):
                if q_f[j]:
                    oracle = min(Fraction(1), p_f[j]/q_f[j])
                    a = acceptance_probability(p, q, j)
                    self.assertAlmostEqual(a,float(oracle),places=15)
                    accepted[j]=q[j]*a
            rejection = sum(max(Fraction(0),qj-pj) for pj,qj in zip(p_f,q_f))
            if rejection:
                r = correction_distribution(p,q)
                expected = dist([float(max(Fraction(0),pj-qj)/rejection)
                                 for pj,qj in zip(p_f,q_f)])
                torch.testing.assert_close(r, expected, atol=2e-15, rtol=0.)
                accepted += float(rejection)*r
            else:
                with self.assertRaises(ValueError):
                    correction_distribution(p,q)
            torch.testing.assert_close(accepted, p, atol=2e-15, rtol=0.)

    def test_filtered_action_distributions_include_zeros(self):
        # the filters are applied first; the support of q and p may differ under nucleus/top-k.
        cfg = SamplingConfig(temperature=0.7, top_k=3, top_p=.8)
        p = token_distribution(dist([5.,4.,3.,2.,1.,0.]),cfg,pad_id=4,bos_id=5)
        q = token_distribution(dist([3.,4.,5.,1.,2.,0.]),cfg,pad_id=4,bos_id=5)
        accepted = dist([0.]*6)
        for j in range(6):
            if q[j].item() > 0.:
                accepted[j] = q[j]*acceptance_probability(p,q,j)
        out = accepted+(1.-accepted.sum())*correction_distribution(p,q)
        torch.testing.assert_close(out,p,atol=2e-15,rtol=0.)
        self.assertEqual(out[4].item(),0.)
        self.assertEqual(out[5].item(),0.)

    def test_greedy_tie_stability_after_token_distribution(self):
        cfg = SamplingConfig(temperature=0.)
        p = token_distribution(dist([2.,2.,0.,0.]),cfg,pad_id=2,bos_id=3)
        q = token_distribution(dist([1.,2.,0.,0.]),cfg,pad_id=2,bos_id=3)
        self.assertEqual(p.argmax().item(), 0)
        self.assertEqual(q.argmax().item(), 1)
        self.assertEqual(acceptance_probability(p,q,1), 0.)
        torch.testing.assert_close(correction_distribution(p,q),p,atol=0.,rtol=0.)

    def test_local_rng_reproducibility_and_support(self):
        probs = dist([0.,.1,.3,0.,.6])
        before = torch.random.get_rng_state().clone()
        a, b = torch.Generator().manual_seed(31), torch.Generator().manual_seed(31)
        seq_a = [draw_distribution(probs,a) for _ in range(50)]
        seq_b = [draw_distribution(probs,b) for _ in range(50)]
        self.assertEqual(seq_a,seq_b)
        self.assertTrue(all(x in (1,2,4) for x in seq_a))
        self.assertTrue(torch.equal(torch.random.get_rng_state(),before))

    def test_one_hot_draw(self):
        rng = torch.Generator().manual_seed(33)
        self.assertEqual(draw_distribution(dist([0.,1.,0.]),rng),1)
        self.assertEqual(draw_distribution(dist([1.]),rng),0)

    def test_invalid_distributions(self):
        good = dist([.5,.5])
        bad = (
            [.5,.5], torch.tensor([.5,.5]), dist([-.1,1.1]), dist([.3,.3]),
            dist([float("nan"),1.]), dist([float("inf"),0.]),
            dist([]), dist([[.5,.5]]), dist([.5,.5]).to_sparse(),
            torch.empty(2, dtype=torch.float64,device="meta"),
        )
        for x in bad:
            with self.subTest(value=repr(x)), self.assertRaises((ValueError,TypeError)):
                acceptance_probability(good,x,0)
            with self.assertRaises((ValueError,TypeError)):
                correction_distribution(x,good)
            with self.assertRaises((ValueError,TypeError)):
                draw_distribution(x,torch.Generator().manual_seed(0))

    def test_bad_vocab_and_token(self):
        p,q = dist([.5,.5]), dist([.2,.3,.5])
        with self.assertRaisesRegex(ValueError,"vocabulary"):
            acceptance_probability(p,q,0)
        with self.assertRaisesRegex(ValueError,"vocabulary"):
            correction_distribution(p,q)
        for tok in (-1,2,True,0.,None):
            with self.subTest(token=tok),self.assertRaisesRegex(ValueError,"token"):
                acceptance_probability(p,p,tok)
        with self.assertRaisesRegex(ValueError,"generator"):
            draw_distribution(p,None)

    def test_no_mutation_and_no_grad(self):
        p, q = dist([.6,.4]).requires_grad_(), dist([.4,.6]).requires_grad_()
        old_p, old_q = p.clone(), q.clone()
        acceptance_probability(p,q,0)
        corr = correction_distribution(p,q)
        self.assertFalse(corr.requires_grad)
        self.assertTrue(torch.equal(p,old_p))
        self.assertTrue(torch.equal(q,old_q))
