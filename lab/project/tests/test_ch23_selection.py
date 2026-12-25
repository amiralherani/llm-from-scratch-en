"""CH23: the selection rule without evaluating test or running the model."""
import math
from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_ch23 import select_epoch


def observations(values):
    return [{"epoch": i, "val": {"mean_nll": v}} for i, v in enumerate(values)]


class TestValidationSelection(TestCase):
    def test_minimum_among_trained_epochs(self):
        self.assertEqual(select_epoch(observations([1., 5., 2., 4.]), 3), 2)

    def test_baseline_is_ineligible(self):
        self.assertEqual(select_epoch(observations([0., 5.]), 1), 1)

    def test_exact_tie_prefers_earliest(self):
        self.assertEqual(select_epoch(observations([5., 3., 3., 3.]), 3), 1)

    def test_entire_fixed_budget_required(self):
        for values, epochs in [([4., 2.], 2), ([4.], 0), ([4., 2.], True)]:
            with self.subTest(values=values, epochs=epochs), self.assertRaises(RuntimeError):
                select_epoch(observations(values), epochs)

    def test_epoch_labels_cannot_reorder_or_duplicate(self):
        for bad in (2, 0, True):
            rows = observations([4., 3., 2.])
            rows[1]["epoch"] = bad
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                select_epoch(rows, 2)

    def test_nll_requires_finite_nonnegative_numeric(self):
        for bad in (math.nan, math.inf, -math.inf, -1., True, "2"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                select_epoch(observations([4., bad]), 1)
