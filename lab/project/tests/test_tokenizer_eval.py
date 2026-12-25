"""Tests of the numeric contracts and of selection restricted to the validation split (CH02)."""
from dataclasses import dataclass
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arabic_llm.corpus import prepare_corpus, read_corpus

from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tokenizer_eval import (
    ValidationCandidate, choose_validation_candidate, evaluate_languages,
    macro_tokens_per_byte, measure,
)


@dataclass(frozen=True)
class Record:
    text: str
    language: str


class TokenizerEvaluationTests(unittest.TestCase):
    def test_byte_baseline_counts_unicode_codepoints_not_graphemes(self):
        # two Unicode code points in one Arabic letter with a vowel mark, and one emoji; 8 bytes in total.
        tok = ByteBPETokenizer()
        row = measure(tok, ["\u0639\u0650", "😀"])
        self.assertEqual((row["documents"], row["utf8_bytes"], row["codepoints"]), (2, 8, 3))
        self.assertEqual(row["content_tokens"], 8)
        self.assertEqual(row["bytes_per_token"], 1.0)
        self.assertAlmostEqual(row["tokens_per_codepoint"], 8 / 3)
        self.assertEqual(row["exact_roundtrips"], 2)
        self.assertTrue(row["all_roundtrips_exact"])

    def test_empty_metrics_are_defined_without_fake_ratios(self):
        row = measure(ByteBPETokenizer(), [])
        self.assertEqual((row["documents"], row["content_tokens"]), (0, 0))
        self.assertIsNone(row["all_roundtrips_exact"])
        self.assertIsNone(row["tokens_per_byte"])
        self.assertIsNone(row["bytes_per_token"])
        self.assertIsNone(row["tokens_per_codepoint"])
        empty_text = measure(ByteBPETokenizer(), [""])
        self.assertTrue(empty_text["all_roundtrips_exact"])
        self.assertIsNone(empty_text["bytes_per_token"])

    def test_aggregate_from_raw_counts(self):
        records = [Record("hello", "en"), Record("\u0639\u0631\u0628\u064a\u0629", "ar"), Record("!", "en")]
        totals = evaluate_languages(ByteBPETokenizer(), records)
        self.assertEqual(totals["overall"]["utf8_bytes"], 16)
        self.assertEqual(totals["overall"]["documents"], 3)
        self.assertEqual(totals["by_language"]["en"]["utf8_bytes"], 6)
        self.assertEqual(totals["by_language"]["ar"]["utf8_bytes"], 10)

    def test_macro_equal_language_weights_not_pooled_bytes(self):
        # ar = 4 bytes, with a smaller BPE output; en = 100 bytes. We do not weigh English down because of its length.
        tok = ByteBPETokenizer().fit(["\u0639\u0627"] * 3, vocab_size=262)
        result = evaluate_languages(tok, [Record("\u0639\u0627", "ar"), Record("x" * 100, "en")])
        self.assertEqual(result["by_language"]["ar"]["content_tokens"], 1)
        self.assertEqual(result["by_language"]["en"]["content_tokens"], 100)
        self.assertEqual(macro_tokens_per_byte(result), Fraction(5, 8))
        self.assertNotEqual(macro_tokens_per_byte(result), Fraction(101, 104))

    def test_selection_objective_precedes_vocab_tie_break(self):
        docs = [Record("\u0639\u0627", "ar"), Record("aa", "en")]
        baseline = ByteBPETokenizer()
        bpe = ByteBPETokenizer().fit(["\u0639\u0627", "aa"] * 4, vocab_size=263)
        base_candidate = ValidationCandidate(259, 259, evaluate_languages(baseline, docs))
        better = ValidationCandidate(320, bpe.vocab_size, evaluate_languages(bpe, docs))
        self.assertIs(choose_validation_candidate([base_candidate, better]), better)

    def test_tie_break_actual_then_cap_and_order_independence(self):
        docs = [Record("\u0639", "ar"), Record("a", "en")]
        vals = evaluate_languages(ByteBPETokenizer(), docs)
        c1 = ValidationCandidate(768, 270, vals)
        c2 = ValidationCandidate(512, 270, vals)
        c3 = ValidationCandidate(320, 275, vals)
        self.assertIs(choose_validation_candidate([c1, c3, c2]), c2)
        self.assertIs(choose_validation_candidate([c2, c3, c1]), c2)

    def test_missing_or_empty_language_rejected(self):
        baseline = ByteBPETokenizer()
        for docs in ([Record("a", "en")], [Record("", "ar"), Record("a", "en")], []):
            with self.assertRaises(ValueError):
                macro_tokens_per_byte(evaluate_languages(baseline, docs))

    def test_roundtrip_failure_rejected(self):
        metrics = evaluate_languages(ByteBPETokenizer(), [Record("\u0639", "ar"), Record("a", "en")])
        metrics["overall"]["exact_roundtrips"] = 1
        with self.assertRaises(ValueError):
            macro_tokens_per_byte(metrics)

    def test_no_special_tokens_in_metrics(self):
        tok = ByteBPETokenizer()
        value = measure(tok, ["<BOS><EOS>"])
        self.assertEqual(value["content_tokens"], len("<BOS><EOS>"))

    def test_duplicate_candidate_caps_fail(self):
        vals = evaluate_languages(ByteBPETokenizer(), [Record("\u0639", "ar"), Record("a", "en")])
        with self.assertRaises(ValueError):
            choose_validation_candidate([ValidationCandidate(320, 265, vals),
                                         ValidationCandidate(320, 270, vals)])


class EndToEndValidationProtocolTests(unittest.TestCase):
    @staticmethod
    def _runner():
        script_path = Path(__file__).resolve().parents[1] / "scripts/run_ch02.py"
        spec = importlib.util.spec_from_file_location("run_ch02_for_test", script_path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        return runner

    @staticmethod
    def _fixture(path, ar_count, en_count):
        # unique synthetic documents, each an independent group, to measure the test's contract.
        records = []
        for lang, count in (("ar", ar_count), ("en", en_count)):
            body = "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u060c \u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0631\u0628\u064a\u0629" if lang == "ar" else "hello English, hello English"
            for index in range(count):
                identifier = f"{lang}-{index:03d}"
                records.append({
                    "id": identifier, "group_id": identifier, "language": lang,
                    "source": "unit-test fixture", "license": "author-created test fixture",
                    "text": body + " " + str(index),
                })
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                        encoding="utf-8")

    def test_insufficient_language_preflight_runs_no_fit_or_evaluation(self):
        runner = self._runner()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.jsonl"
            # ar=30 gives three Arabic documents for each final split; fewer than the five.
            self._fixture(source, ar_count=30, en_count=60)
            with patch.object(ByteBPETokenizer, "fit") as fit, patch.object(runner, "evaluate_languages") as evaluate:
                with self.assertRaisesRegex(ValueError, "need >= 5 ar in val; got 3"):
                    runner.run(source, root / "out", root / "prepared")
                fit.assert_not_called()
                evaluate.assert_not_called()
            self.assertFalse((root / "out").exists())
            self.assertFalse((root / "prepared").exists())

    def test_train_only_fit_frozen_before_test_and_replay(self):
        runner = self._runner()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.jsonl"
            self._fixture(source, ar_count=60, en_count=60)
            expected = prepare_corpus(
                read_corpus(source), seed=runner.SEED, ratios=runner.RATIOS,
                split_policy=runner.SPLIT_POLICY,
            )
            expected_train = [doc.text for doc in expected.splits["train"]]
            expected_test = {doc.id for doc in expected.splits["test"]}
            fit_calls, final_calls = [], []
            first_output = root / "out1"
            original_fit = ByteBPETokenizer.fit
            original_evaluate = runner.evaluate_languages

            def fit_spy(self, texts, vocab_size, *, min_frequency=2):
                texts = list(texts)
                self_test.assertEqual(texts, expected_train)
                fit_calls.append(vocab_size)
                return original_fit(self, texts, vocab_size, min_frequency=min_frequency)

            def eval_spy(tokenizer, docs):
                docs = tuple(docs)
                if {doc.id for doc in docs} == expected_test:
                    # the final measurement may not happen before the chosen tokenizer is saved.
                    frozen = ByteBPETokenizer.load(first_output / "tokenizer_ch02.json")
                    self.assertIn(tokenizer.merges, ((), frozen.merges))
                    final_calls.append(tokenizer.merges)
                return original_evaluate(tokenizer, docs)

            self_test = self
            with patch.object(ByteBPETokenizer, "fit", new=fit_spy), patch.object(runner, "evaluate_languages", new=eval_spy):
                report = runner.run(source, first_output, root / "prepared1")
            self.assertEqual(fit_calls, list(runner.CAPS[1:]))
            self.assertEqual(len(final_calls), 1 if report["selected"]["vocab_cap"] == 259 else 2)
            self.assertEqual(final_calls[0], ())
            second_output = root / "out2"
            runner.run(source, second_output, root / "prepared2")
            for name in ("tokenizer_ch02.json", "ch02_report.json", "ch02_metrics.csv"):
                self.assertEqual((first_output / name).read_bytes(), (second_output / name).read_bytes())
            for name in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json"):
                self.assertEqual((root / "prepared1" / name).read_bytes(), (root / "prepared2" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
