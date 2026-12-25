"""Fault tests for CH33 immutable experiment and independent event/accounting audit."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_ch33 as run
import audit_ch33 as audit


def synthetic_row():
    # A fully accepted block with a bonus, followed by a rejection and EOS correction.
    # This deliberately exercises branches absent from the very short real val outputs.
    event1 = dict(prefix_length=3, candidates=[1, 2, 3, 4], accepted_count=4,
                  correction_token=None, bonus_token=5, target_input_positions=7,
                  draft_input_positions=7, target_rollback_positions=0, draft_rollback_positions=0,
                  acceptance_probabilities=[1., .7, .99, 1.], acceptance_uniforms=[.1, .2, .3, .4])
    event2 = dict(prefix_length=8, candidates=[10, 11, 258], accepted_count=1,
                  correction_token=258, bonus_token=None, target_input_positions=4,
                  draft_input_positions=4, target_rollback_positions=2, draft_rollback_positions=2,
                  acceptance_probabilities=[.8, .2], acceptance_uniforms=[.3, .5])
    return dict(prompt_ids=[257, 20, 21], generated_ids=[1, 2, 3, 4, 5, 10, 258],
                gamma=4, method="sample", events=[event1,event2],
                rounds=2, proposed_tokens=7, accepted_tokens=5, discarded_tokens=2,
                rejections=1, correction_tokens=1, bonus_tokens=1,
                target_forward_calls=2, draft_forward_calls=9, forward_calls=11,
                target_forward_token_positions=11, draft_forward_token_positions=11,
                forward_token_positions=22, target_rollback_positions=2, draft_rollback_positions=2,
                peak_target_cache_bytes=5632, peak_draft_cache_bytes=5632, peak_combined_cache_bytes=11264)


class CH33ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.prior, *_ = run.load_config()
        cls.rows = audit.read_jsonl(ROOT / "artifacts/ch33_rollouts.jsonl")
        cls.old = audit.read_jsonl(ROOT / "artifacts/ch31_rollouts.jsonl")
        cls.report = audit.load(ROOT / "artifacts/ch33_report.json")

    def test_frozen_protocol(self):
        self.assertEqual(self.cfg["gamma"], 4)
        self.assertEqual(self.cfg["draft"]["variant"], "int4")
        self.assertEqual(self.cfg["draft"]["group_size"], 32)
        self.assertEqual(self.cfg["budget"], dict(rollouts=168, greedy_exact_required=8,
                                                 sampled_rollouts=160, model_updates=0,
                                                 test_model_evaluations=0))
        self.assertEqual(self.cfg["modes"], self.prior["modes"])
        self.assertEqual(run.CONFIG_SHA256, audit.CONFIG_SHA)

    def test_mutated_protocol_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_bytes(run.CONFIG.read_bytes() + b"\n")
            with patch.object(run, "CONFIG", p), self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                run.load_config()

    def test_false_reference_even_with_resealed_config_rejected(self):
        bad = copy.deepcopy(self.cfg)
        bad["references"]["draft_checkpoint"]["sha256"] = "0" * 64
        raw = json.dumps(bad, sort_keys=True).encode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_bytes(raw)
            with patch.object(run, "CONFIG", p), patch.object(run, "CONFIG_SHA256", hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(RuntimeError, "frozen reference"):
                    run.load_config()

    def test_retuned_gamma_rejected_even_with_resealed_config(self):
        bad = copy.deepcopy(self.cfg)
        bad["gamma"] = 2
        raw = json.dumps(bad, sort_keys=True).encode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_bytes(raw)
            with patch.object(run, "CONFIG", p), patch.object(run, "CONFIG_SHA256", hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(RuntimeError, "predeclared draft/gamma/budget"):
                    run.load_config()

    def test_existing_outputs_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ch33_rollouts.jsonl"
            p.write_bytes(b"sentinel")
            with patch.object(run, "load_config") as load, self.assertRaisesRegex(RuntimeError, "already exist"):
                run.execute(p.parent)
            load.assert_not_called()
            self.assertEqual(p.read_bytes(), b"sentinel")

    def test_synthetic_bonus_and_correction_rounds(self):
        row = synthetic_row()
        self.assertEqual(audit.reconstruct_rounds(row, self.cfg), {k:row[k] for k in audit.WORK})

    def test_synthetic_bad_decisions(self):
        for field, value in (("acceptance_probabilities", [.8, .9]),
                             ("acceptance_uniforms", [.3, .1]),
                             ("acceptance_uniforms", [.3, 1.]),
                             ("acceptance_probabilities", [.8, float("inf")]),
                             ("acceptance_probabilities", [.8])):
            with self.subTest(field=field, value=value), self.assertRaises(RuntimeError):
                row = synthetic_row()
                row["events"][1][field] = value
                audit.reconstruct_rounds(row, self.cfg)
        # The exact tie u == alpha is rejection (not acceptance).
        row = synthetic_row()
        row["events"][1]["acceptance_uniforms"][-1] = .2
        audit.reconstruct_rounds(row, self.cfg)

    def test_synthetic_bad_event_structure(self):
        faults = [(0, "bonus_token", None), (0, "bonus_token", 258),
                  (1, "correction_token", 11), (1, "candidates", [10, 258, 11]),
                  (1, "candidates", [10, 11, 257]), (1, "candidates", [10, 11]),
                  (1, "accepted_count", -1), (1, "prefix_length", 7),
                  (1, "draft_rollback_positions", 1), (0, "target_input_positions", 6)]
        for i, field, value in faults:
            with self.subTest(i=i, field=field, value=value), self.assertRaises(RuntimeError):
                row = synthetic_row()
                row["events"][i][field] = value
                audit.reconstruct_rounds(row, self.cfg)

    def test_synthetic_bad_counter_or_ids(self):
        for field in (*audit.WORK, "forward_calls", "forward_token_positions"):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                row = synthetic_row()
                row[field] += 1
                audit.reconstruct_rounds(row, self.cfg)
        row = synthetic_row()
        row["generated_ids"][-2] = 99
        with self.assertRaisesRegex(RuntimeError, "reconstructed completion"):
            audit.reconstruct_rounds(row, self.cfg)

    def test_actual_paired_rows_and_mode_summaries(self):
        self.assertEqual(audit.validate_rows(self.rows,self.old,self.cfg), self.report["historical_comparison"])
        self.assertEqual(run.summary_rows(self.rows,self.cfg), self.report["summaries"])
        self.assertEqual(audit.aggregate(self.rows),run.aggregate(self.rows))

    def test_pair_inventory_faults(self):
        cases = (self.rows[:-1], self.rows[:1] + self.rows[:-1], list(reversed(self.rows)))
        for bad in cases:
            with self.subTest(n=len(bad)), self.assertRaises(RuntimeError):
                audit.validate_rows(bad,self.old,self.cfg)

    def test_paired_metadata_raw_reward_and_counters_faults(self):
        faults = (("seed", 0), ("split", "test"), ("reward", 1), ("text", "forged"),
                  ("same_generated_ids", False), ("same_stop_reason", False),
                  ("historical_target_calls", 0), ("sequential_same_length_positions", 0),
                  ("peak_combined_cache_bytes", 0), ("gamma", 1))
        for field,value in faults:
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                audit.validate_rows(rows,self.old,self.cfg)

    def test_resealed_rollout_ledger_rejected(self):
        # Rehash a structurally altered JSONL in a copied report. This must fail
        # independent event reconstruction even though hashes now match.
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)
            rows=copy.deepcopy(self.rows)
            rows[0]["events"][0]["target_input_positions"]+=1
            path=output/"ch33_rollouts.jsonl"
            path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
            summary=output/"ch33_summary.csv"
            summary.write_bytes((ROOT/"artifacts/ch33_summary.csv").read_bytes())
            report=copy.deepcopy(self.report)
            report["artifacts"]["ch33_rollouts.jsonl"]=audit.meta(path)
            (output/"ch33_report.json").write_text(json.dumps(report),encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"target verification input positions"):
                audit.audit(output)

    def test_independent_audit_replay(self):
        got = audit.audit(ROOT / "artifacts")
        self.assertEqual(got,audit.load(ROOT / "artifacts/ch33_independent_audit.json"))
        self.assertEqual(got["model_forwards_by_audit"],0)
        self.assertEqual(got["test_tokenizations_by_audit"],0)


if __name__ == "__main__":
    unittest.main()
