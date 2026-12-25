"""Tests of the CH29 gates without evaluating the real test data or training."""
from copy import deepcopy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_ch29 as command


def row(name):
    r={k:None for k in command.ROW_FIELDS}
    r.update(model=name,id="synthetic",sample_index=0,generated_ids=[1,2],reward=0)
    return r


def parity_fixture():
    rows=[row(n) for n in command.MODELS]
    prior27=deepcopy(rows[:3])
    prior28=[{**deepcopy(rows[1]),"model":"control_sft"}]
    prior28.extend({k:deepcopy(v) for k,v in r.items() if k in command.CH28_SHORT_FIELDS} for r in rows[3:])
    return rows,prior27,prior28


class CH29GateTests(unittest.TestCase):
    def test_preregistered_config_identity(self):
        cfg=command.load_config()
        self.assertEqual(cfg["budget"]["rollouts"],1000)
        self.assertEqual(cfg["budget"]["model_updates"],0)
        self.assertEqual(cfg["handoff"]["model"],"grpo")
        self.assertFalse(cfg["handoff"]["new_checkpoint"])

    def test_exact_parity_including_sft_alias(self):
        a,b,c=parity_fixture()
        result=command.check_historical_parity(a,b,c,expected_rows=5)
        self.assertTrue(result["all_exact"])
        self.assertEqual(result["by_model"],{n:1 for n in command.MODELS})
        self.assertEqual(result["ch28_sft_alias_rows"],1)

    def test_parity_rejects_changed_ids(self):
        a,b,c=parity_fixture()
        a[-1]["generated_ids"]=[1,9]
        with self.assertRaisesRegex(RuntimeError,"historical output drift"):
            command.check_historical_parity(a,b,c,expected_rows=5)

    def test_parity_rejects_alias_drift(self):
        a,b,c=parity_fixture()
        c[0]["reward"]=1
        with self.assertRaisesRegex(RuntimeError,"alias differs"):
            command.check_historical_parity(a,b,c,expected_rows=5)

    def test_parity_rejects_missing_or_duplicate_rows(self):
        a,b,c=parity_fixture()
        with self.assertRaisesRegex(RuntimeError,"historical coverage"):
            command.check_historical_parity(a[:-1],b,c,expected_rows=5)
        with self.assertRaisesRegex(RuntimeError,"duplicate rollout"):
            command.check_historical_parity(a+[a[0]],b,c,expected_rows=5)

    def test_parity_rejects_extra_historical_field(self):
        a,b,c=parity_fixture()
        c[-1]["operation"]="unexpected"
        with self.assertRaisesRegex(RuntimeError,"historical row schema"):
            command.check_historical_parity(a,b,c,expected_rows=5)

    def test_bad_checkpoint_blocks_before_rlvr_data(self):
        with TemporaryDirectory() as folder, patch.object(command,"load_config",return_value={}), \
             patch.object(command,"prepare_models",side_effect=RuntimeError("checkpoint invalid")), \
             patch.object(command,"load_rlvr_splits") as data:
            with self.assertRaisesRegex(RuntimeError,"checkpoint invalid"):
                command.execute(Path(folder))
            data.assert_not_called()

    def test_historical_parity_failure_blocks_test_encoding_and_generation(self):
        train=[SimpleNamespace(id="train1")]
        val=[SimpleNamespace(id="val1")]
        test=[SimpleNamespace(id="test1")]
        splits={"train":train,"val":val,"test":test}
        data=SimpleNamespace(splits=splits,fingerprint="f",split_fingerprints={})
        prompts={"train1":(1,2),"val1":(1,3)}
        cfg={"split_counts":{"train":1,"val":1,"test":1},"budget":{"historical_train_val_rollouts":5}}
        oldreport={"config":{},"status":"PASS","frozen_data":{"fingerprint":"f","split_fingerprints":{},
                   "prompt_plan_sha256":command.digest(prompts)}}
        models={n:object() for n in command.MODELS}
        meta={n:{"model_sha256_before":"dummy"} for n in command.MODELS}
        with TemporaryDirectory() as folder, patch.object(command,"load_config",return_value=cfg), \
             patch.object(command,"prepare_models",return_value=(models,meta,object())), \
             patch.object(command,"load_rlvr_splits",return_value=data), \
             patch.object(command,"read_json",side_effect=[{},oldreport]), \
             patch.object(command,"encode_records",return_value=prompts) as encode, \
             patch.object(command,"run_reward_fixtures",return_value=[{"passed":True}]*24), \
             patch.object(command,"probe_model",return_value=[]) as probe, \
             patch.object(command,"read_rows",return_value=[]), \
             patch.object(command,"check_historical_parity",side_effect=RuntimeError("historical mismatch")):
            with self.assertRaisesRegex(RuntimeError,"historical mismatch"):
                command.execute(Path(folder))
            encode.assert_called_once()
            self.assertEqual(encode.call_args.args[2],train+val)
            self.assertEqual(probe.call_count,5)
            for call in probe.call_args_list:
                self.assertEqual(set(call.args[4]),{"train","val"})

    def test_existing_output_blocks_loading(self):
        with TemporaryDirectory() as folder:
            out=Path(folder)/command.FILES[0]
            out.write_text("protected",encoding="utf-8")
            with patch.object(sys,"argv",["run_ch29.py","--output-dir",folder]), \
                 patch.object(command,"execute") as execute:
                with self.assertRaisesRegex(RuntimeError,"outputs already exist"):
                    command.main()
                execute.assert_not_called()
            self.assertEqual(out.read_text(),"protected")

if __name__=="__main__": unittest.main()
