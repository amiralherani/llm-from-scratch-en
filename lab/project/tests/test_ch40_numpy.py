"""CH40 optional independent NumPy reference tests, no PyTorch required."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE=importlib.util.find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np
    from arabic_llm.ch40_numpy import (
        ROOT,STAGES,FrozenBPE,load_weights,full_logits,greedy,assistant_nll,shapes,rope
    )

@unittest.skipUnless(AVAILABLE,"optional NumPy oracle dependency not installed")
class NumPyOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=FrozenBPE()
        cls.w=load_weights("base")

    def test_exact_weight_shapes(self):
        self.assertEqual(set(self.w),set(shapes()))
        self.assertEqual(sum(w.size for w in self.w.values()),918656)
        for name,w in self.w.items():
            self.assertEqual(w.shape,shapes()[name])
            self.assertFalse(w.flags.writeable)
            self.assertTrue(np.isfinite(w).all())

    def test_three_lineages(self):
        for stage in STAGES:
            self.assertEqual(sum(w.size for w in load_weights(stage).values()),918656)

    def test_tokenizer_utf8(self):
        text="\u0627\u0644\u0639\u0631\u0628\u064a\u0629 and English ✓"
        self.assertEqual(self.tok.decode(self.tok.encode(text)),text)
        for row in ("baseline_evaluation.json","sft_evaluation.json","dpo_evaluation.json"):
            r=json.loads((ROOT/"artifacts/ch39"/row).read_bytes())["evaluation"]["records"][0]
            self.assertEqual(self.tok.prompt(r["messages"]),r["prompt_ids"])

    def test_causal_and_shapes(self):
        x=full_logits(self.w,[257,10,11,12])
        y=full_logits(self.w,[257,10,11,13])
        self.assertEqual(x.shape,(4,1024))
        np.testing.assert_allclose(x[:3],y[:3],rtol=1e-11,atol=1e-11)
        self.assertGreater(float(np.max(np.abs(x[3]-y[3]))),1e-4)

    def test_rotation_norm(self):
        x=np.arange(2*4*32,dtype=np.float64).reshape(2,4,32)
        y=rope(x)
        np.testing.assert_allclose(np.sum(x*x,axis=-1),np.sum(y*y,axis=-1),rtol=1e-12)

    def test_known_greedy_and_nll(self):
        r=json.loads((ROOT/"artifacts/ch39/baseline_evaluation.json").read_bytes())["evaluation"]["records"][0]
        got,margin=greedy(self.w,r["prompt_ids"],len(r["generated_ids"]))
        self.assertEqual(got,r["generated_ids"])
        self.assertGreaterEqual(margin,0)
        target=r["teacher_forced"]["answer_ids"]
        self.assertAlmostEqual(assistant_nll(self.w,r["prompt_ids"],target)/len(target),
                               r["teacher_forced"]["mean_nll"],places=4)

    def test_input_reject(self):
        for ids in ([],[256],[True],[1024],[257]*257):
            with self.assertRaises(ValueError):
                full_logits(self.w,ids)
        with self.assertRaises(ValueError):
            greedy(self.w,[257]*256,1)
        with self.assertRaises(ValueError):
            self.tok.prompt([{"role":"assistant","content":"invalid"}])

    def test_bad_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/STAGES["sft"][0]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"bad bytes")
            with self.assertRaisesRegex(ValueError,"SHA"):
                load_weights("sft",t)
            with self.assertRaises(ValueError):
                load_weights("unknown",t)

if __name__=="__main__":
    unittest.main()
