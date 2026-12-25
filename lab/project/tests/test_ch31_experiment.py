"""Tests of the gates and the work record without retraining or test inference."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_ch31 as command
import audit_ch31 as audit

def fixture():
    old={k:None for k in command.ch30.ROW_FIELDS}
    old.update(mode="greedy",id="toy",sample_index=0,model="grpo",split="val",
               prompt_ids=[257,1,2],generated_ids=[3,4,258],seed=5,
               forward_calls=3,forward_token_positions=12,reward=0)
    current={**deepcopy(old),**command.expected_work(3,3,512),
             "oracle_max_abs_logit_error":1e-6,"oracle_max_scaled_logit_error":0.02,
             "oracle_logits_compared":3840}
    cfg={"model":dict(n_layers=2,n_kv_heads=2,head_dim=16,dtype_bytes=4,vocab_size=768)}
    return current,old,cfg

class CH31GateTests(unittest.TestCase):
    def test_frozen_config(self):
        cfg,prior,report=command.load_config()
        self.assertEqual(cfg["budget"]["rollouts"],168)
        self.assertEqual(cfg["budget"]["test_model_evaluations"],0)
        self.assertEqual(cfg["budget"]["model_updates"],0)
        self.assertEqual(cfg["modes"],prior["modes"])
        self.assertEqual(report["budget"]["forward_token_positions"],17899)
        self.assertEqual(command.memory_bytes_per_position(cfg),512)
        self.assertEqual(command.CONFIG_SHA256,audit.CONFIG_SHA)

    def test_mutated_config_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"modified.json"
            p.write_bytes(command.CONFIG.read_bytes()+b"\n")
            with patch.object(command,"CONFIG",p),self.assertRaisesRegex(RuntimeError,"config SHA-256 mismatch"):
                command.load_config()

    def test_bad_reference_rejected(self):
        with patch.object(command,"file_meta",return_value={"sha256":"changed"}),self.assertRaisesRegex(RuntimeError,"dependency"):
            command.load_config()

    def test_existing_output_protected(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(command,"load_config") as load:
            p=Path(folder)/command.FILES[0]
            p.write_text("protected")
            with self.assertRaisesRegex(RuntimeError,"outputs already exist"):
                command.execute(folder)
            load.assert_not_called()
            self.assertEqual(p.read_text(),"protected")

    def test_work_boundary_zero_one_many(self):
        self.assertEqual(command.expected_work(128,0,512),
                         dict(forward_calls=0,forward_token_positions=0,full_prefix_token_positions=0,
                              prefill_token_positions=0,decode_token_positions=0,peak_cache_bytes=0))
        one=command.expected_work(3,1,512)
        self.assertEqual(one["forward_token_positions"],3)
        self.assertEqual(one["full_prefix_token_positions"],3)
        self.assertEqual(one["decode_token_positions"],0)
        many=command.expected_work(3,3,512)
        self.assertEqual(many["forward_token_positions"],5)
        self.assertEqual(many["full_prefix_token_positions"],12)
        self.assertEqual(many["peak_cache_bytes"],2560)

    def test_historical_and_independent_valid(self):
        r,o,cfg=fixture()
        self.assertEqual(command.historical_parity([r],[o],1),audit.validate_rows([r],[o],cfg))
        self.assertEqual(audit.stats([r],cfg),command.work_summary([r]))

    def test_bad_seed_or_token_or_test_split(self):
        for k,x in (("seed",7),("generated_ids",[3,258]),("split","test")):
            with self.subTest(k=k):
                r,o,cfg=fixture()
                r[k]=x
                with self.assertRaisesRegex(RuntimeError,"historical output drift"):
                    command.historical_parity([r],[o],1)
                with self.assertRaisesRegex(RuntimeError,"historical row semantics"):
                    audit.validate_rows([r],[o],cfg)

    def test_false_counters_rejected(self):
        for k in ("forward_calls","forward_token_positions","full_prefix_token_positions",
                  "prefill_token_positions","decode_token_positions","peak_cache_bytes","oracle_logits_compared"):
            with self.subTest(k=k):
                r,o,cfg=fixture()
                r[k]+=1
                with self.assertRaises(RuntimeError):
                    audit.validate_rows([r],[o],cfg)

    def test_invalid_oracle_metrics_rejected(self):
        for k,x in (("oracle_max_scaled_logit_error",1.01),("oracle_max_abs_logit_error",float("nan")),
                    ("oracle_max_abs_logit_error",-1.0),("oracle_max_scaled_logit_error",float("inf"))):
            with self.subTest(k=k,x=x):
                r,o,cfg=fixture()
                r[k]=x
                with self.assertRaises(RuntimeError):
                    audit.validate_rows([r],[o],cfg)

    def test_duplicate_missing_or_schema(self):
        r,o,cfg=fixture()
        for rows in ([],[r,r]):
            with self.assertRaises(RuntimeError):
                command.historical_parity(rows,[o],1)
            with self.assertRaises(RuntimeError):
                audit.validate_rows(rows,[o],cfg)
        r.pop("peak_cache_bytes")
        with self.assertRaisesRegex(RuntimeError,"row schema"):
            audit.validate_rows([r],[o],cfg)

if __name__=="__main__":
    unittest.main()
