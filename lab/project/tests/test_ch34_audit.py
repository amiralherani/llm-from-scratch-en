"""Independent audit checks: forged logs fail even when shape/denominator look plausible."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_ch34 as audit


class TestIndependentCH34Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT
        cls.art = ROOT / "artifacts"
        cls.report = audit.load(cls.art / "ch34_report.json")
        cls.cfg, cls.refs = audit.check_config(ROOT, cls.report)
        cls.tasks, cls.texts, cls.manifest = audit.read_data(ROOT, cls.refs, cls.report)
        cls.bpe = audit.RawBPE(audit.load(cls.refs["tokenizer"]))
        cls.prompts, cls.plans = audit.reencode_plans(cls.bpe, cls.tasks, cls.texts,
                                                    cls.cfg, cls.report)
        cls.task_rows = audit.jsonl(cls.art / "ch34_task_runs.jsonl")
        cls.text_rows = audit.jsonl(cls.art / "ch34_text_runs.jsonl")

    def test_full_independent_audit(self):
        result = audit.audit(self.art)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["independent_task_rows"], 144)
        self.assertEqual(result["independent_passage_rows"], 48)
        self.assertEqual(result["summary_rows"], 18)
        self.assertEqual(result["paired_contrasts"], 6)

    def test_duplicate_json_key_and_nonfinite_constants_rejected(self):
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                audit.strict_json(raw)

    def test_confined_reference_paths(self):
        with self.assertRaises(ValueError):
            audit.confined(ROOT, "../external")

    def test_independent_bpe_unicode_roundtrip(self):
        for text in ("\u0627\u0644\u0639\u0631\u0628\u064a\u0629", "The quick fox", "\u0661\u0667", "A\nB", "é"):
            ids = self.bpe.encode(text)
            self.assertEqual(self.bpe.decode(ids), (text, True))
        self.assertEqual(self.bpe.decode([0xFF]), ("\ufffd", False))

    def test_independent_integer_and_choice_grammar(self):
        for raw in ("7", "\u0667", "\u06f7", " \t\u0667\n"):
            self.assertEqual(audit.normalized_answer(raw, "integer"), "7")
        for raw in ("07", "\u06677", "7.0", "7 or 8", "answer 7", "+7", "-0", "７"):
            self.assertIsNone(audit.normalized_answer(raw, "integer"))
        for raw in ("B", "b", " B "):
            self.assertEqual(audit.normalized_answer(raw, "choice"), "B")
        for raw in ("B.", "A,B", "Ｂ", "(B)"):
            self.assertIsNone(audit.normalized_answer(raw, "choice"))

    def _check_tasks(self, rows):
        return audit.check_task_rows(rows, self.tasks, self.prompts, self.cfg, self.bpe)

    def _check_texts(self, rows):
        return audit.check_text_rows(rows, self.texts, self.plans, self.cfg, self.bpe)

    def test_changed_score_and_expected_answer_rejected(self):
        for changes in ({"score": 1}, {"expected": "99"}, {"output_text": "43"},
                        {"outcome": "correct"}, {"normalized_output": "43"}):
            rows = copy.deepcopy(self.task_rows)
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                self._check_tasks(rows)

    def test_changed_token_and_seed_rejected(self):
        for changes in ({"output_ids": [256]}, {"output_ids": [258,258]},
                        {"prompt_ids": []}, {"seed": 0}):
            rows = copy.deepcopy(self.task_rows)
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                self._check_tasks(rows)

    def test_changed_generation_counter_and_status_rejected(self):
        for changes in ({"forward_calls": self.task_rows[0]["forward_calls"]+1},
                        {"peak_cache_bytes": 0}, {"status": "incomplete"},
                        {"utf8_valid": False}, {"stop_reason": "max_new_tokens"}):
            rows = copy.deepcopy(self.task_rows)
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                self._check_tasks(rows)

    def test_missing_or_duplicate_generation_row_rejected(self):
        for rows in (self.task_rows[:-1], self.task_rows+[self.task_rows[-1]],
                     [self.task_rows[0]]+self.task_rows[:-1]):
            with self.assertRaises(ValueError):
                self._check_tasks(rows)

    def test_changed_target_count_and_byte_denominator_rejected(self):
        for changes in ({"target_count": 1}, {"content_target_count": 0}, {"utf8_bytes": 2},
                        {"forward_token_positions": 0}, {"text_ids": []}):
            rows = copy.deepcopy(self.text_rows)
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                self._check_texts(rows)

    def test_forged_loss_sums_rejected(self):
        for changes in ({"sum_nll": 0.0}, {"content_sum_nll": 0.0},
                        {"token_nll": [0.0]*len(self.text_rows[0]["token_nll"])},
                        {"token_nll": [float("nan")]*len(self.text_rows[0]["token_nll"])}):
            rows = copy.deepcopy(self.text_rows)
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                self._check_texts(rows)

    def test_report_changed_ppl_rejected(self):
        report = copy.deepcopy(self.report)
        report["language_model"]["methods"]["base"]["overall"]["perplexity"] *= 0.5
        with self.assertRaises(ValueError):
            audit.summaries_and_csv(self.art, report, self.cfg, self.task_rows,
                                    self.text_rows, self.plans, self.texts)

    def test_claimed_model_change_rejected(self):
        report = copy.deepcopy(self.report)
        report["models"]["base"]["model_sha256_after"] = "0"*64
        with self.assertRaises(ValueError):
            audit.check_model_lineage(self.cfg, self.refs, report)

    def test_budget_update_and_historical_scoring_rejected(self):
        for key in ("model_updates", "historical_test_forwards"):
            report = copy.deepcopy(self.report)
            report["budget"][key] = 1
            with self.assertRaises(ValueError):
                audit.check_budget(report,self.task_rows,self.text_rows)

    def test_paired_group_bootstrap_nonzero_delta(self):
        old = [{"id":"a-ar","group_id":"a","score":0},{"id":"a-en","group_id":"a","score":0},
               {"id":"b-ar","group_id":"b","score":1},{"id":"b-en","group_id":"b","score":0}]
        new = [dict(old[0],score=1),dict(old[1],score=1),old[2],old[3]]
        result = audit.paired_counts(old,new,2000,42)
        self.assertEqual(result["delta_accuracy"], 0.5)
        self.assertEqual((result["bootstrap"]["lower"], result["bootstrap"]["upper"]), (0.0,1.0))
        self.assertEqual((result["both_correct"],result["improved"],result["regressed"],
                          result["both_wrong"]),(1,2,0,1))


if __name__ == "__main__":
    unittest.main()
