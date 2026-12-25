"""CH34: independent tests of the causal shift, the budgets, and keeping the failure cases."""
from __future__ import annotations
from dataclasses import replace
from hashlib import sha256
import math
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_ch34 as run
from arabic_llm.cached_inference_engine import CachedInferenceResult
from arabic_llm.evaluation_data import load_evaluation_data
from arabic_llm.tokenizer import ByteBPETokenizer


class ToyLM(torch.nn.Module):
    """Represents a non-constant row as a function of its input token; it catches shift/gather errors."""
    def __init__(self,context=3,v=5):
        super().__init__()
        self.config=SimpleNamespace(context_length=context,vocab_size=v)
        self.calls=[]
    def forward(self,x,*,segment_ids,position_ids,valid_mask):
        assert x.dtype == torch.long and tuple(x.shape[:1]) == (1,)
        assert torch.equal(segment_ids,torch.zeros_like(x))
        assert torch.equal(position_ids,torch.arange(x.shape[1]).unsqueeze(0))
        assert valid_mask.all() and x.shape[1]<=self.config.context_length
        assert not torch.is_grad_enabled()
        self.calls.append(x[0].tolist())
        return x.float().unsqueeze(-1)*torch.arange(self.config.vocab_size,dtype=torch.float32)/8


class CH34RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=run.load_config()
        cls.data=load_evaluation_data(ROOT)
        cls.tokenizer=ByteBPETokenizer.load(ROOT/"artifacts/tokenizer_ch02.json")
        cls.prompts,cls.texts=run.encode_plans(cls.cfg,cls.tokenizer,cls.data)
        cls.task=cls.data.tasks[0]

    @staticmethod
    def scalar_nll(x,y,v=5):
        z=[x*j/8 for j in range(v)]
        m=max(z)
        return m+math.log(sum(math.exp(a-m) for a in z))-z[y]

    def test_all_short_targets_once_shift(self):
        model=ToyLM(context=8).eval()
        ids=[0,2,3,1,4]
        result=run.passage_nll(model,ids)
        expected=[self.scalar_nll(a,b) for a,b in zip(ids[:-1],ids[1:])]
        self.assertEqual(model.calls,[ids[:-1]])
        self.assertEqual(result["target_count"],4)
        self.assertEqual(result["content_target_count"],3)
        for x,y in zip(result["token_nll"],expected):
            self.assertAlmostEqual(x,y,places=13)
        self.assertAlmostEqual(result["sum_nll"],sum(expected),places=13)
        self.assertAlmostEqual(result["content_sum_nll"],sum(expected[:-1]),places=13)

    def test_rolling_window_scores_each_target_once(self):
        model=ToyLM(context=3).eval()
        ids=[0,2,3,1,4,3,4]
        result=run.passage_nll(model,ids)
        expected=[self.scalar_nll(a,b) for a,b in zip(ids[:-1],ids[1:])]
        self.assertEqual(model.calls,[[0,2,3],[2,3,1],[3,1,4],[1,4,3]])
        self.assertEqual(result["target_count"],6)
        self.assertEqual(result["forward_calls"],4)
        self.assertEqual(result["forward_token_positions"],12)
        for x,y in zip(result["token_nll"],expected):
            self.assertAlmostEqual(x,y,places=13)

    def test_passage_eval_mode_required(self):
        with self.assertRaisesRegex(RuntimeError,"requires eval"):
            run.passage_nll(ToyLM(),[0,1])

    def test_bad_ids_and_nonfinite_logit_rejected(self):
        model=ToyLM().eval()
        for ids in ([0],[0,5],[0,True],[0,-1]):
            with self.subTest(ids=ids),self.assertRaisesRegex(RuntimeError,"invalid teacher"):
                run.passage_nll(model,ids)
        with patch.object(model,"forward",return_value=torch.full((1,1,5),float("nan"))):
            with self.assertRaisesRegex(RuntimeError,"logits invalid"):
                run.passage_nll(model,[0,1])

    def test_token_plan_predeclared(self):
        self.assertEqual(run.digest({"prompt_ids":self.prompts,"text_ids":self.texts}),
                         self.cfg["token_plan_sha256"])
        self.assertEqual(len(self.prompts),24)
        self.assertEqual(len(self.texts),8)
        self.assertEqual(sum(len(x)-1 for x in self.texts.values()),549)
        self.assertTrue(all(len(x)+16<=128 for x in self.prompts.values()))
        self.assertEqual(sha256(run.CONFIG.read_bytes()).hexdigest(),run.CONFIG_SHA256)

    def test_tampered_config_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"cfg.json"
            p.write_bytes(run.CONFIG.read_bytes()+b"\n")
            with patch.object(run,"CONFIG",p),self.assertRaisesRegex(RuntimeError,"config SHA"):
                run.load_config()

    def test_passage_tampered_ids_rejected_and_logged(self):
        record=self.data.texts[0]
        ids=self.texts[record.id][:-1]
        with self.assertRaisesRegex(RuntimeError,"passage token contract"):
            run.evaluate_passage(None,self.tokenizer,record,ids)
        r=run.run_passage("base",None,self.tokenizer,record,ids)
        self.assertEqual(r["status"],"failed")
        self.assertIsNone(r["sum_nll"])
        self.assertIsNone(r["target_count"])

    def fake_engine(self,output_ids,stop="eos",text=None,valid=True):
        tokenizer=self.tokenizer
        prompt=self.prompts[self.task.id]
        n,p=len(output_ids),len(prompt)
        output=tuple(output_ids)
        result=CachedInferenceResult(prompt,output,prompt+output,
            tokenizer.decode(output,errors="replace") if text is None else text,valid,stop,
            n,p+n-1,p,n-1,(p+n-1)*512,1,n-1)
        return SimpleNamespace(tokenizer=tokenizer,generate_ids=lambda *a,**k:result),result

    def test_task_correct_and_paired_seed(self):
        ids=self.tokenizer.encode(self.task.expected,add_eos=True)
        engine,_=self.fake_engine(ids)
        a=run.run_task(self.cfg,"base",engine,self.task,self.prompts[self.task.id])
        b=run.run_task(self.cfg,"grpo",engine,self.task,self.prompts[self.task.id])
        self.assertEqual((a["outcome"],a["score"],a["normalized_output"]),
                         ("correct",1,self.task.expected))
        self.assertEqual(a["seed"],b["seed"])

    def test_invalid_utf8_retained(self):
        ids=(255,self.tokenizer.EOS_ID)
        engine,_=self.fake_engine(ids,valid=False)
        r=run.run_task(self.cfg,"base",engine,self.task,self.prompts[self.task.id])
        self.assertEqual(r["outcome"],"invalid")
        self.assertEqual(r["output_ids"],list(ids))
        self.assertFalse(r["utf8_valid"])

    def test_incomplete_retains_score_zero(self):
        ids=(ord("1"),)*16
        engine,_=self.fake_engine(ids,stop="max_new_tokens")
        r=run.run_task(self.cfg,"base",engine,self.task,self.prompts[self.task.id])
        self.assertEqual(r["outcome"],"incomplete")
        self.assertEqual(r["score"],0)

    def test_engine_exception_kept_without_fabricating_counts(self):
        def fail(*a,**k):
            raise TimeoutError("test")
        r=run.run_task(self.cfg,"base",SimpleNamespace(generate_ids=fail),self.task,self.prompts[self.task.id])
        self.assertEqual(r["outcome"],"timeout")
        self.assertEqual(r["score"],0)
        self.assertIsNone(r["output_ids"])
        self.assertTrue(all(r[k] is None for k in run.COUNTERS))

    def test_counter_or_decoded_text_corruption_hard_failure(self):
        ids=self.tokenizer.encode(self.task.expected,add_eos=True)
        engine,result=self.fake_engine(ids)
        for corrupted,reason in ((replace(result,forward_calls=100),"cache accounting"),
                                  (replace(result,text="tampered"),"raw IDs/decode")):
            engine.generate_ids=lambda *a,**k:corrupted
            with self.subTest(reason=reason),self.assertRaisesRegex(RuntimeError,reason):
                run.run_task(self.cfg,"base",engine,self.task,self.prompts[self.task.id])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/run.FILES[0]
            p.write_text("preserve")
            with self.assertRaisesRegex(RuntimeError,"already exist"):
                run.execute(d)
            self.assertEqual(p.read_text(),"preserve")

    def test_actual_artifact_coverage_and_binding(self):
        report=json.loads((ROOT/"artifacts"/run.FILES[0]).read_bytes())
        self.assertEqual(report["status"],"PASS")
        self.assertEqual(report["config_sha256"],run.CONFIG_SHA256)
        self.assertEqual(report["budget"]["task_runs"],144)
        self.assertEqual(report["budget"]["passage_runs"],48)
        self.assertEqual(report["budget"]["model_updates"],0)
        self.assertEqual(report["budget"]["historical_test_forwards"],0)
        self.assertTrue(report["checkpoint_files_unchanged"])
        for name in run.MODELS:
            self.assertEqual(report["models"][name]["model_sha256_before"],self.cfg["model_sha256"][name])
            self.assertEqual(report["models"][name]["model_sha256_after"],self.cfg["model_sha256"][name])
        for filename in run.FILES[1:]:
            self.assertEqual(run.file_meta(ROOT/"artifacts"/filename),report["artifacts"][filename])


if __name__ == "__main__":
    unittest.main()
