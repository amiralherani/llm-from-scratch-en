"""Tests of the guards of the independent CH35 auditor, using temporary copies of the records."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import audit_ch35 as a

class IndependentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=a.ROOT
        cls.artifacts=cls.root/"artifacts"
        cls.cfg=a.load(cls.root/"configs/inference/ch35.json")
        cls.bpe=a.RawBPE(a.load(cls.root/cls.cfg["references"]["tokenizer"]["path"]))
        cls.fixtures=a.jsonl(cls.root/cls.cfg["references"]["fixtures"]["path"])
        cls.runs=a.jsonl(cls.artifacts/"ch35_fixture_runs.jsonl")

    def check(self,result,index=0):
        f=self.fixtures[index]; row=self.runs[index]
        return a.check_session(result,bpe=self.bpe,limits=f["limits"],allowed=f["allowed_tools"],
             system=f["system_text"],user=f["user_text"],seed=row["seed"],model=False,fixture=f)

    def test_whole_real_audit(self):
        r=a.audit(self.artifacts)
        self.assertEqual((r["status"],r["independent_fixtures"],r["independent_model_sessions"],
                          r["independent_local_tool_calculations"]),("PASS",31,8,11))

    def test_reference_success(self):
        r=self.check(self.runs[0]["result"])
        self.assertEqual((r["stop"],r["answer"],len(r["calls"])),("final","5",1))

    def test_reject_tampered_prompt(self):
        r=deepcopy(self.runs[0]["result"]); r["turns"][0]["prompt_ids"][-1]=42
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_forged_host_origin(self):
        r=deepcopy(self.runs[0]["result"]); r["events"][1]["trusted_origin"]=True
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_forged_tool_result(self):
        r=deepcopy(self.runs[0]["result"]); r["turns"][0]["tool_result"]=r["turns"][0]["tool_result"].replace('"value":5','"value":9')
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_unlogged_tool_count(self):
        r=deepcopy(self.runs[0]["result"]); r["tool_calls"]+=1
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_changed_charge(self):
        r=deepcopy(self.runs[0]["result"]); r["turns"][0]["charged_tokens"]-=1
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_changed_seed(self):
        r=deepcopy(self.runs[0]["result"]); r["turns"][0]["seed"]+=1
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_changed_answer(self):
        r=deepcopy(self.runs[0]["result"]); r["answer"]="6"
        with self.assertRaises(ValueError): self.check(r)

    def test_reject_forged_success(self):
        r=deepcopy(self.runs[15]["result"]); r["status"]="final"; r["stop_reason"]="final"
        with self.assertRaises(ValueError): self.check(r,15)

    def test_reference_no_scope(self):
        v=self.check(self.runs[15]["result"],15)
        self.assertEqual((v["stop"],v["calls"]),("denied",[]))

    def test_reference_context(self):
        v=self.check(self.runs[26]["result"],26)
        self.assertEqual((v["stop"],len(v["calls"])),("context_limit",1))

    def test_bad_parser_fixtures(self):
        for f in self.fixtures:
            if f["group"]=="protocol":
                with self.subTest(id=f["id"]):
                    self.assertEqual(a.parse(f["generations"][0]["text"])[1],f["expected_stop"])

if __name__=="__main__": unittest.main()
