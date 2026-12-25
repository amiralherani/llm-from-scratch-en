"""Tests of the training plan contract, the saved log, and the final restore of CH38."""
from __future__ import annotations
import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hashlib
import math
import unittest
import torch
from arabic_llm.capstone_inference import configure_cpu_runtime
from arabic_llm.ch38_data import prepare_ch38_data
from arabic_llm.ch38_train import ROOT, build_plan, restore_model, _validate_plan, _make_engine
from arabic_llm.training_checkpoint import DataCursor
from arabic_llm.model_budget import parameter_counts
from arabic_llm.sft_checkpoint import model_digest

class CH38TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_cpu_runtime()
        cls.temp=TemporaryDirectory(prefix="ch38_test_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.prepared=prepare_ch38_data(Path(cls.temp.name),root=ROOT)
        cls.plan=build_plan(cls.prepared,root=ROOT)
        cls.artif=ROOT/"artifacts/ch38"
        cls.report=json.loads((cls.artif/"training_report.json").read_text())
        cls.ckpt=cls.artif/"terminal.ckpt"

    def test_bound_report_plan(self):
        p,r=self.plan,self.report
        self.assertEqual(p.binding.to_dict(),r["binding"])
        self.assertEqual(p.run_contract,r["run_contract"])
        self.assertEqual(parameter_counts(p.binding.config)["total"],r["parameters"])
        self.assertEqual(p.train.target_count,r["train_targets_per_epoch"])
        self.assertEqual(p.val.target_count,r["val_targets_per_pass"])

    def test_epoch_coverage_and_test_excluded(self):
        train_ids={d.id for d in self.prepared.frozen_data.splits["train"]}
        test_ids={d.id for d in self.prepared.frozen_data.splits["test"]}
        for epoch in self.plan.windows:
            observed={s.doc_id for w in epoch for b in w for row in b.rows for s in row.segments}
            self.assertEqual(observed,train_ids)
            self.assertFalse(observed & test_ids)
            self.assertEqual(sum(b.target_count for w in epoch for b in w),self.plan.train.target_count)
        self.assertTrue(all(s.doc_id not in test_ids for row in self.plan.val.rows for s in row.segments))

    def test_full_terminal_cursor_and_seen_targets(self):
        p,r=self.plan,self.report
        self.assertEqual(r["cursor"],{"epoch":len(p.windows),"next_window":0})
        self.assertEqual(r["successful_updates"],r["attempted_windows"])
        self.assertEqual(r["successful_updates"],sum(p.binding.windows_per_epoch))
        self.assertEqual(r["trained_targets"],len(p.windows)*p.train.target_count)
        self.assertEqual(r["unique_train_target_positions"],p.train.target_count)
        self.assertEqual(r["test_tokens_encoded"],0)
        self.assertEqual(r["test_model_forwards"],0)

    def test_window_ledger_finite_and_cursor(self):
        p,r=self.plan,self.report
        cursor=DataCursor(0,0)
        n=0
        for i,w in enumerate(r["windows"],1):
            self.assertEqual(w["cursor_before"],{"epoch":cursor.epoch,"next_window":cursor.next_window})
            self.assertEqual(w["update"],i)
            self.assertFalse(w["skipped"])
            self.assertTrue(all(math.isfinite(w[k]) for k in ("mean_nll","sum_nll","grad_norm","lr")))
            self.assertLessEqual(w["clipped_grad_norm"],1.000001)
            self.assertAlmostEqual(w["sum_nll"]/w["target_count"],w["mean_nll"],places=11)
            n+=w["target_count"]
            cursor=cursor.advance(p.binding)
            self.assertEqual(w["cursor_after"],{"epoch":cursor.epoch,"next_window":cursor.next_window})
        self.assertEqual(n,r["trained_targets"])

    def test_epoch_observations(self):
        r=self.report
        self.assertEqual([m["epoch"] for m in r["observations"]],list(range(len(self.plan.windows)+1)))
        for m in r["observations"]:
            for split in ("train","val"):
                self.assertTrue(math.isfinite(m[split]["mean_nll"]))
                self.assertAlmostEqual(math.exp(m[split]["mean_nll"]),m[split]["perplexity"],places=8)

    def test_resume_evidence(self):
        r=self.report["resume_verification"]
        self.assertEqual(r["status"],"PASS")
        self.assertTrue(r["exact_metrics"] and r["exact_model_and_optimizer"])
        self.assertTrue(r["continued_from_restored_engine"])
        e=self.plan.run_contract["config"]["training"]["resume_after_epoch"]
        self.assertEqual(r["cursor_before"],{"epoch":e,"next_window":0})
        self.assertEqual(r["model_sha_before"],self.report["observations"][e]["model_sha256"])
        self.assertEqual(r["update"],sum(self.plan.binding.windows_per_epoch[:e])+1)

    def test_initial_seed_digest(self):
        eng=_make_engine(self.plan)
        self.assertEqual(model_digest(eng.model),self.report["initial_model_sha256"])
        self.assertNotEqual(self.report["initial_model_sha256"],self.report["final_model_sha256"])

    def test_wrong_run_contract_rejected(self):
        contract=copy.deepcopy(self.plan.run_contract)
        contract["config"]["selection"]="choose last minute"
        with self.assertRaisesRegex(ValueError,"run contract changed"):
            _validate_plan(replace(self.plan,run_contract=contract))

    def test_bad_checkpoint_sha_rejected(self):
        with self.assertRaisesRegex(ValueError,"SHA mismatch"):
            restore_model(self.plan,self.ckpt,expected_sha256="0"*64)

    def test_terminal_restore_exact(self):
        a=self.report
        self.assertEqual(hashlib.sha256(self.ckpt.read_bytes()).hexdigest(),a["checkpoint_sha256"])
        r=restore_model(self.plan,self.ckpt,expected_sha256=a["checkpoint_sha256"])
        self.assertEqual(model_digest(r.engine.model),a["final_model_sha256"])
        self.assertEqual(r.engine.completed_updates,a["successful_updates"])
        self.assertEqual(r.cursor,DataCursor(len(self.plan.windows),0))

if __name__ == "__main__":
    unittest.main()
