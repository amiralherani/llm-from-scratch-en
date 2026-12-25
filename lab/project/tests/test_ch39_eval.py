"""Independent CH39 scorer and numerical oracle tests."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import math

import torch
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.chat_template import Message
from arabic_llm.ch39_eval import (
    ROOT, STAGES, BUDGET, compare_reports, direct_greedy, load_plan, score_answer,
    stable_nll_terms, teacher_forced,
)
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.tokenizer import ByteBPETokenizer

CALL='{"v":1,"type":"call","tool":"add","args":{"a":2,"b":3}}'


class CH39ScoreTests(TestCase):
    def score(self,kind,expected,actual,stop="eos",valid=True):
        return score_answer(kind,expected,actual,utf8_valid=valid,stop_reason=stop)

    def test_exact_integer(self):
        self.assertEqual(self.score("arithmetic","-3","-3")["success"],1)
        self.assertEqual(self.score("arithmetic","-3","3")["reason"],"incorrect")
        self.assertEqual(self.score("arithmetic","0","0")["success"],1)

    def test_integer_malformed(self):
        for a in ("03","-0","3.0","+3","\u0663","3\n"," 3","3 "):
            self.assertEqual(self.score("arithmetic","3",a)["reason"],"malformed")

    def test_literal_exact_no_trim(self):
        self.assertEqual(self.score("format","A-B","A-B")["success"],1)
        self.assertEqual(self.score("format","A-B","A-B ")["reason"],"incorrect")
        self.assertEqual(self.score("context","B","b")["reason"],"incorrect")
        self.assertEqual(self.score("context","B","")["reason"],"malformed")

    def test_requires_eos(self):
        got=self.score("arithmetic","2","2","max_new_tokens")
        self.assertTrue(got["content_matches_reference"])
        self.assertEqual(got["reason"],"incomplete")
        self.assertEqual(got["success"],0)

    def test_utf8_precedence(self):
        self.assertEqual(self.score("format","A","A","context_limit",False)["reason"],"invalid_utf8")

    def test_tool_structural_equivalence(self):
        out='{ "args": {"b":3, "a":2}, "tool":"add","v":1,"type":"call" }'
        got=self.score("tool",CALL,out)
        self.assertTrue(got["schema_valid"])
        self.assertEqual(got["success"],1)

    def test_tool_correct_schema_wrong_args(self):
        got=self.score("tool",CALL,CALL.replace('"a":2','"a":6'))
        self.assertEqual(got["reason"],"incorrect")
        self.assertTrue(got["schema_valid"])

    def test_tool_reject_bool_float_duplicate_unknown(self):
        for a in (CALL.replace('"a":2','"a":true'),CALL.replace('"a":2','"a":2.0'),
                  CALL.replace('"a":2','"a":2,"a":2'),CALL.replace('"add"','"shell"'),
                  '[1,2]', '{"v":1,"type":"final","answer":"5"}'):
            got=self.score("tool",CALL,a)
            self.assertFalse(got["schema_valid"])
            self.assertEqual(got["reason"],"malformed")
            self.assertEqual(got["success"],0)

    def test_schema_not_success_if_incomplete(self):
        got=self.score("tool",CALL,CALL,"context_limit")
        self.assertTrue(got["schema_valid"])
        self.assertEqual(got["reason"],"incomplete")
        self.assertEqual(got["success"],0)


class CH39OracleTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"tok.json"
        self.tok=ByteBPETokenizer()
        self.tok.save(self.path)
        cfg=ModelConfig(profile="ch39_oracle_fixture",vocab_size=259,context_length=96,
                        d_model=8,n_layers=2,n_q_heads=2,n_kv_heads=1,head_dim=4,
                        ffn_hidden_dim=16,binding_mode="frozen",
                        tokenizer_sha256=sha256(self.path.read_bytes()).hexdigest())
        self.model=PackedDecoderLM(cfg,seed=3909)
        self.model.eval()

    def test_uniform_loss(self):
        got=stable_nll_terms(torch.zeros(3,4), (0,2,3))
        self.assertTrue(all(abs(g-math.log(4))<1e-12 for g in got))

    def test_loss_reject_invalid_labels(self):
        with self.assertRaises(ValueError):
            stable_nll_terms(torch.zeros(1,4), (4,))

    def test_teacher_only_final_answer(self):
        prompt=(Message("system","Integer only"),Message("user","2+3?"))
        got=teacher_forced(self.model,self.tok,prompt,"5")
        self.assertEqual(got["target_count"],2)
        self.assertEqual(got["answer_ids"],[53,self.tok.EOS_ID])
        self.assertLessEqual(got["max_abs_mean_nll_ch25_delta"],2e-6)

    def test_teacher_reject_prior_assistant(self):
        prompt=(Message("user","Hi"),Message("assistant","Hi"),Message("user","Again"))
        with self.assertRaises(ValueError):
            teacher_forced(self.model,self.tok,prompt,"A")

    def test_oracle_cached_agree(self):
        prompt=(self.tok.BOS_ID,65,66)
        oracle=direct_greedy(self.model,self.tok,prompt,budget=7)
        engine=CachedInferenceEngine(self.model,self.tok,tokenizer_path=self.path)
        result=engine.generate_ids(prompt,max_new_tokens=7)
        self.assertEqual(oracle["generated_ids"],list(result.generated_ids))
        self.assertEqual(oracle["stop_reason"],result.stop_reason)
        n=len(result.generated_ids)
        self.assertEqual(oracle["positions"],len(prompt)*n+n*(n-1)//2)

    def test_reference_budget_predeclared(self):
        self.assertEqual(load_plan(ROOT)["task_budget"]["max_new_tokens"],BUDGET)
        with self.assertRaises(ValueError):
            direct_greedy(self.model,self.tok,(self.tok.BOS_ID,),96)


class CH39CompareTests(TestCase):
    def make_reports(self):
        reports=[]
        for stage in STAGES:
            records=[{"id":str(i),"group_id":"g"+str(i//2),"language":"ar" if i%2==0 else "en",
                      "kind":"context","messages":[{"role":"user","content":"some"+str(i)}],
                      "expected":"A","prompt_ids":[257,2,i],"teacher_forced":{"answer_ids":[65,258]},
                      "score":{"success":int(i==0 and stage!="base")}} for i in range(24)]
            docs=[{"id":str(i),"target_count":5,"target_ids_sha256":str(i)} for i in range(14)]
            reports.append({"stage":stage,"training_config_sha256":"x","evaluation_plan_sha256":"y",
                            "data_manifest_sha256":"z","tokenizer_sha256":"t","model_sha256":stage,
                            "checkpoint_sha256":stage,"evaluation":{"records":records,"summary":{},
                            "by_kind":{},"by_language":{},"oracle":{"greedy_decisions":1}},
                            "ch38_reserved":{"records":docs,"summary":{}}})
        return reports

    def test_comparison_paired_counts(self):
        got=compare_reports(self.make_reports())
        self.assertTrue(got["same_tasks_and_targets"])
        self.assertEqual(got["paired_success_counts"]["base_to_sft"]["improved"],1)
        self.assertEqual(got["paired_success_counts"]["base_to_sft"]["both_wrong"],23)

    def test_comparison_reject_missing_task(self):
        reports=self.make_reports()
        reports[1]["evaluation"]["records"].pop()
        with self.assertRaises(ValueError):
            compare_reports(reports)

    def test_comparison_reject_teacher_reference_mutation(self):
        reports=self.make_reports()
        reports[2]["evaluation"]["records"][0]["teacher_forced"]["answer_ids"]=[1,258]
        with self.assertRaises(ValueError):
            compare_reports(reports)

    def test_comparison_reject_plain_target_mutation(self):
        reports=self.make_reports()
        reports[2]["ch38_reserved"]["records"][0]["target_ids_sha256"]="other"
        with self.assertRaises(ValueError):
            compare_reports(reports)
