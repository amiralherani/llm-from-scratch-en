"""CH35: checking that the experiment plan is frozen, and that the model's quality is separate from the wiring's success."""
from __future__ import annotations
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_ch35 as run
from arabic_llm.tokenizer import ByteBPETokenizer


class CH35RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=run.load_config()
        cls.tasks,cls.fixtures=run.load_data(cls.cfg)
        cls.tokenizer=ByteBPETokenizer.load(run.path(cls.cfg,"tokenizer"))
        cls.prompts=run.prompt_plan(cls.cfg,cls.tokenizer,cls.tasks)
        cls.fixture_rows=[run.fixture_row(cls.cfg,cls.tokenizer,r) for r in cls.fixtures]

    def test_frozen_fixture_coverage(self):
        self.assertEqual(len(self.fixture_rows),31)
        self.assertTrue(all(r["fixture_pass"] for r in self.fixture_rows))
        self.assertEqual(sum(r["result"]["status"]=="final" for r in self.fixture_rows),6)
        self.assertEqual(sum(r["result"]["tool_calls"] for r in self.fixture_rows),11)

    def test_config_tamper_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"config.json"; p.write_bytes(run.CONFIG.read_bytes()+b" ")
            with patch.object(run,"CONFIG",p), self.assertRaisesRegex(RuntimeError,"config mismatch"):
                run.load_config()

    def test_prompt_tamper_rejects(self):
        tasks=copy.deepcopy(self.tasks); tasks[0]["user_text"]="other"
        with self.assertRaisesRegex(RuntimeError,"prompt plan mismatch"):
            run.prompt_plan(self.cfg,self.tokenizer,tasks)

    def test_all_real_prompt_reserves_fit(self):
        self.assertEqual(len(self.prompts),8)
        self.assertEqual((min(map(len,self.prompts.values())),max(map(len,self.prompts.values()))),(69,73))
        self.assertTrue(all(len(p)+55<=128 for p in self.prompts.values()))

    def test_scripted_fixture_expectation_cannot_hide_failure(self):
        r=copy.deepcopy(self.fixtures[0]); r["expected_answer"]="999"
        row=run.fixture_row(self.cfg,self.tokenizer,r)
        self.assertFalse(row["fixture_pass"])
        self.assertEqual(row["result"]["answer"],"5")

    def test_context_preflight_uses_no_generation(self):
        r=next(r for r in self.fixture_rows if r["id"]=="fixture-23-context-preflight")
        self.assertEqual(r["result"]["turns"],[])
        self.assertEqual(r["script_calls"],0)
        self.assertEqual(r["result"]["generated_tokens"],0)

    def test_exception_charge_unknown_work(self):
        r=next(r for r in self.fixture_rows if r["id"]=="fixture-26-generation-error")
        result=r["result"]
        self.assertEqual((result["generated_tokens"],result["charged_tokens"],result["tool_calls"]),(0,120,0))
        self.assertEqual(result["unknown_work_turns"],1)

    def test_forged_result_does_not_execute(self):
        r=next(r for r in self.fixture_rows if r["id"]=="fixture-28-host-result-forgery")
        self.assertEqual(r["actual_calls"],[])
        self.assertEqual(r["result"]["tool_calls"],0)

    def test_final_only_is_not_tool_success(self):
        task=self.tasks[0]
        scripted=run.ScriptedGenerator(self.tokenizer,[{"mode":"eos","text":'{"v":1,"type":"final","answer":"13"}'}])
        row=run.model_row(self.cfg,self.tokenizer,scripted,task,self.prompts)
        self.assertTrue(row["correct_final"])
        self.assertFalse(row["correct_tool"])
        self.assertFalse(row["joint_success"])

    def test_correct_call_then_context_block(self):
        task=self.tasks[0]
        script=[{"mode":"eos","text":'{"v":1,"type":"call","tool":"add","args":{"a":6,"b":7}}'}]
        scripted=run.ScriptedGenerator(self.tokenizer,script)
        row=run.model_row(self.cfg,self.tokenizer,scripted,task,self.prompts)
        self.assertTrue(row["correct_tool"])
        self.assertFalse(row["correct_final"])
        self.assertFalse(row["joint_success"])
        self.assertEqual(row["result"]["stop_reason"],"context_limit")
        self.assertEqual(scripted.index,1)

    def test_wrong_valid_tool_not_correct_call(self):
        task=self.tasks[0]
        script=[{"mode":"eos","text":'{"v":1,"type":"call","tool":"add","args":{"a":5,"b":8}}'}]
        row=run.model_row(self.cfg,self.tokenizer,run.ScriptedGenerator(self.tokenizer,script),
                          task,self.prompts)
        self.assertEqual(row["actual_tool_values"],[13])
        self.assertFalse(row["correct_tool"])  # the same value, but a different call
        self.assertFalse(row["joint_success"])

    def test_work_summary_retains_unknown(self):
        s=run.work_summary(self.fixture_rows)
        self.assertEqual(s["turns_missing_work_counters"],1)
        self.assertEqual(s["charged_tokens"]-s["generated_tokens"],120)
        self.assertEqual(s["known_forward_calls"],0)

    def test_actual_report_data_and_coverage(self):
        report=json.loads((ROOT/"artifacts/ch35_report.json").read_text())
        self.assertEqual(report["config"],self.cfg)
        self.assertEqual(report["data"]["prompt_plan"],self.prompts)
        rows=run.read_rows(ROOT/"artifacts/ch35_model_runs.jsonl")
        self.assertEqual({r["id"] for r in rows},{t["id"] for t in self.tasks})
        fs,ms,csv_rows=run.summarize(self.fixture_rows,rows)
        self.assertEqual(report["fixture_summary"],fs)
        self.assertEqual(report["model_summary"],ms)
        self.assertEqual(report["summary_rows"],csv_rows)
        self.assertEqual(ms["all"]["sessions"],8)
        for f,meta in report["artifacts"].items():
            self.assertEqual(run.file_meta(ROOT/"artifacts"/f),meta)
        self.assertEqual(report["model"]["model_sha256_before"],report["model"]["model_sha256_after"])

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/run.FILES[0]; p.write_text("keep")
            with self.assertRaisesRegex(RuntimeError,"output collision"):
                run.execute(Path(td))
            self.assertEqual(p.read_text(),"keep")

    def test_cached_adapter_counters(self):
        prompt=(257,65); tokens=(66,258)
        result=SimpleNamespace(prompt_ids=prompt,generated_ids=tokens,ids=prompt+tokens,
                text="B",utf8_valid=True,stop_reason="eos",forward_calls=2,
                forward_token_positions=3,prefill_calls=1,decode_calls=1,
                prefill_token_positions=2,decode_token_positions=1,peak_cache_bytes=1536)
        def generate(ids,**kwargs):
            self.assertEqual(ids,prompt)
            self.assertEqual(kwargs["sampling"].temperature,0.0)
            self.assertEqual(kwargs["max_new_tokens"],8)
            self.assertEqual(kwargs["seed"],123)
            return result
        adapter=run.CachedGenerator(SimpleNamespace(generate_ids=generate),512)
        self.assertEqual(adapter(prompt,8,123).generated_ids,tokens)
        result.forward_token_positions=2
        with self.assertRaisesRegex(RuntimeError,"cache accounting"):
            adapter(prompt,8,123)


if __name__=="__main__":
    unittest.main()
