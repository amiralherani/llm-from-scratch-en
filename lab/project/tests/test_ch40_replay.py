import importlib.util
from pathlib import Path
import unittest

p=Path(__file__).resolve().parents[1]/"scripts/compare_ch40_replay.py"
spec=importlib.util.spec_from_file_location("ch40_replay",p)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class ReplayComparisonTests(unittest.TestCase):
    def test_exact(self):
        r=m.compare({"mean_nll":1.0,"ids":[1,2]},{"mean_nll":1.0,"ids":[1,2]})
        self.assertTrue(r["passed"]); self.assertEqual(r["float_changes"],0)
    def test_tiny_numeric(self):
        self.assertTrue(m.compare({"mean_nll":1.0},{"mean_nll":1.000001})["passed"])
    def test_strict_nll(self):
        self.assertFalse(m.compare({"mean_nll":20.0},{"mean_nll":20.0002})["passed"])
    def test_nonfloat_immutable(self):
        for a,b in [(1,2),("a","b"),(True,1),([1,2],[1]),({"x":1},{"y":1})]:
            self.assertFalse(m.compare(a,b)["passed"])
    def test_reject_nonfinite(self):
        self.assertFalse(m.compare(float("inf"),float("inf"))["passed"])
    def test_actual_records(self):
        r=m.evaluate(m.ROOT,m.ROOT/"artifacts/ch40/current_eval")
        self.assertEqual(r["status"],"PASS_NUMERIC_AND_SEMANTIC")
        self.assertEqual(sum(v["greedy_decisions"] for v in r["stages"].values()),1318)

if __name__=="__main__":
    unittest.main()
