"""Tests of the protocol and the gates without test inference or weight changes."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_ch30 as command


def fixture():
    prior={k:None for k in command.ch29.ROW_FIELDS}
    prior.update(model="grpo",split="val",id="synthetic",sample_index=0,
                 prompt_ids=[257,1],generated_ids=[258],reward=0)
    current={**deepcopy(prior),"mode":"greedy","top_p":1.0,
             "forward_calls":1,"forward_token_positions":2}
    cfg={"modes":[{"name":"greedy","sample_indices":[0]}],"budget":{"rollouts":1}}
    return current,prior,cfg,{"synthetic":(257,1)}


class GateTests(unittest.TestCase):
    def test_frozen_config(self):
        result=command.load_config()
        self.assertEqual(result["budget"]["rollouts"],168)
        self.assertEqual(result["split"],"val")
        self.assertEqual(len(result["modes"]),6)
        self.assertEqual(result["oracle"]["transcripts"],12)
        self.assertEqual(result["handoff"]["model"],"grpo")
        self.assertEqual(result["budget"]["model_updates"],0)
        self.assertEqual(result["budget"]["test_model_evaluations"],0)

    def test_reject_modified_config(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"modified.json"
            path.write_bytes(command.CONFIG.read_bytes()+b"\n")
            with patch.object(command,"CONFIG",path), self.assertRaisesRegex(RuntimeError,"config SHA-256 mismatch"):
                command.load_config()

    def test_reject_modified_dependency(self):
        with patch.object(command,"file_meta",return_value={"sha256":"changed"}),self.assertRaisesRegex(RuntimeError,"dependency"):
            command.load_config()

    def test_historical_parity(self):
        current,prior,_,_=fixture()
        actual=command.historical_parity([current],[prior],expected=1)
        self.assertEqual(actual,{"checked_rows":1,"matched_rows":1,"all_exact":True})

    def test_historical_drift(self):
        current,prior,_,_=fixture()
        current["generated_ids"]=[2,258]
        with self.assertRaisesRegex(RuntimeError,"historical output drift"):
            command.historical_parity([current],[prior],expected=1)

    def test_historical_missing(self):
        current,prior,_,_=fixture()
        with self.assertRaisesRegex(RuntimeError,"historical coverage"):
            command.historical_parity([],[prior],expected=1)

    def test_coverage_rejects_duplicate_missing_or_test(self):
        current,_,cfg,prompts=fixture()
        command.validate_coverage([current],cfg,prompts)
        for rows in ([current,current],[]):
            with self.assertRaisesRegex(RuntimeError,"duplicate rollout|rollout coverage"):
                command.validate_coverage(rows,cfg,prompts)
        with self.assertRaisesRegex(RuntimeError,"row/split contract"):
            command.validate_coverage([{**current,"split":"test"}],cfg,prompts)

    def test_existing_output_blocks_run(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(command,"load_config") as load:
            output=Path(folder)/command.FILES[0]
            output.write_text("protected",encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"outputs already exist"):
                command.execute(Path(folder))
            load.assert_not_called()
            self.assertEqual(output.read_text(),"protected")

    def test_checkpoint_failure_blocks_generation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(command,"load_config",return_value={}), \
             patch.object(command,"prepare",side_effect=RuntimeError("checkpoint invalid")), \
             patch.object(command,"probe_mode") as probe:
            with self.assertRaisesRegex(RuntimeError,"checkpoint invalid"):
                command.execute(Path(folder))
            probe.assert_not_called()


if __name__=="__main__":
    unittest.main()
