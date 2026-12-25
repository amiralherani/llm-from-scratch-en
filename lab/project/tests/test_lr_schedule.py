"""CH19: we check the indexing and the limits of the warmup and the decay."""
from dataclasses import FrozenInstanceError
import unittest

from arabic_llm.lr_schedule import WarmupCosineSchedule


class WarmupCosineTests(unittest.TestCase):
    def test_linear_warmup_then_midpoint_and_end(self):
        s = WarmupCosineSchedule(8, 4, .04, .002)
        for k, want in enumerate((.01,.02,.03,.04),1):
            self.assertAlmostEqual(s.lr_at(k),want,places=15)
        self.assertAlmostEqual(s.lr_at(6), .021, places=15)
        self.assertEqual(s.lr_at(8), .002)

    def test_monotonic_in_each_phase(self):
        s = WarmupCosineSchedule(100, 10, 1., .1)
        values = [s.lr_at(k) for k in range(1,101)]
        self.assertTrue(all(a < b for a,b in zip(values[:9],values[1:10])))
        self.assertTrue(all(a > b for a,b in zip(values[9:-1],values[10:])))
        self.assertEqual(values[9],1.)
        self.assertEqual(values[-1],.1)

    def test_no_warmup(self):
        s = WarmupCosineSchedule(5,0,.2,.04)
        self.assertEqual(s.lr_at(1),.2)
        self.assertAlmostEqual(s.lr_at(3),.12,places=15)
        self.assertEqual(s.lr_at(5),.04)

    def test_one_update(self):
        s = WarmupCosineSchedule(1,0,.2,.04)
        self.assertEqual(s.lr_at(1),.2)

    def test_single_warmup_step(self):
        s = WarmupCosineSchedule(2,1,.6,.3)
        self.assertEqual(s.lr_at(1),.6)
        self.assertEqual(s.lr_at(2),.3)

    def test_longest_warmup(self):
        s = WarmupCosineSchedule(5,4,1.,0.)
        self.assertEqual([s.lr_at(k) for k in range(1,6)],[.25,.5,.75,1.,0.])

    def test_constant_cosine_phase(self):
        s = WarmupCosineSchedule(8,2,.04,.04)
        self.assertEqual(s.lr_at(1),.02)
        self.assertEqual([s.lr_at(k) for k in range(2,9)],[.04]*7)

    def test_random_access_and_immutability(self):
        s = WarmupCosineSchedule(9,3,1.,.1)
        x = s.lr_at(5)
        s.lr_at(9);s.lr_at(1);s.lr_at(2)
        self.assertEqual(x,s.lr_at(5))
        with self.assertRaises(FrozenInstanceError):
            s.total_steps=10

    def test_invalid_constructor_args(self):
        bad = [(0,0,1.,0.), (True,0,1.,0.), (2.,0,1.,0.),
               (5,-1,1.,0.), (5,5,1.,0.), (5,6,1.,0.),
               (5,True,1.,0.), (5,2.,1.,0.), (5,2,0.,0.),
               (5,2,True,0.), (5,2,-1.,0.), (5,2,float('inf'),0.),
               (5,2,1.,-.1), (5,2,1.,1.1), (5,2,1.,float('nan')),
               (5,2,10**1000,0.), (5,2,1.,False)]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    WarmupCosineSchedule(*args)

    def test_invalid_update_indices(self):
        s = WarmupCosineSchedule(5,2,1.,0.)
        for k in (0,-1,6,True,2.,'2',None):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):s.lr_at(k)


if __name__ == '__main__':
    unittest.main()
