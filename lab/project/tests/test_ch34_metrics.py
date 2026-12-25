"""CH34: tests independent of neural model, tokenizer and training history."""
from copy import deepcopy
import json
import math
import unittest

from arabic_llm.evaluation_harness import (
    normalize_short_answer, score_task, summarize_language_model, summarize_task_runs,
)
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


TASKS = [
    {"id": "m-" + lang, "group_id": "m", "language": lang,
     "category": "math", "answer_kind": "integer", "expected": "17"}
    for lang in ("ar", "en")
] + [
    {"id": "r-" + lang, "group_id": "r", "language": lang,
     "category": "reading", "answer_kind": "choice", "expected": "B"}
    for lang in ("ar", "en")
]
TEXTS = [
    {"id": "a-" + lang, "group_id": "a", "language": lang, "text": text}
    for lang, text in (("ar", ar("bab")), ("en", "abcde"))
] + [
    {"id": "b-" + lang, "group_id": "b", "language": lang, "text": text}
    for lang, text in (("ar", "\u062f\u0627\u0631"), ("en", "ab"))
]
COUNTS = {"a-ar": 3, "a-en": 6, "b-ar": 2, "b-en": 3}


def task_row(pid, output="17", *, model="old", status="completed",
             stop="eos", sample_index=0, seed=8, **extra):
    return {"model_name": model, "id": pid, "output_text": output,
            "status": status, "stop_reason": stop, "sample_index": sample_index,
            "seed": seed, **extra}


def text_row(pid, nll=3.0, content_nll=2.0, *, model="old", **extra):
    t = next(t for t in TEXTS if t["id"] == pid)
    return {"model_name": model, "id": pid, "status": "completed",
            "target_count": COUNTS[pid], "content_target_count": COUNTS[pid] - 1,
            "sum_nll": nll, "content_sum_nll": content_nll,
            "utf8_bytes": len(t["text"].encode("utf-8")), **extra}


def tasks(rows, **kwargs):
    return summarize_task_runs(TASKS, rows, methods=kwargs.pop("methods", ("old",)), **kwargs)


def texts(rows, **kwargs):
    return summarize_language_model(TEXTS, rows, methods=kwargs.pop("methods", ("old",)),
                                    expected_target_counts=kwargs.pop("expected_target_counts", COUNTS),
                                    **kwargs)


class TestShortAnswer(unittest.TestCase):
    def test_three_digit_alphabets_and_minus(self):
        for answer in ("17", "\u0661\u0667", "\u06f1\u06f7", " \t\u0661\u0667\n"):
            self.assertEqual(normalize_short_answer(answer, "integer"), "17")
        self.assertEqual(normalize_short_answer("-\u06f1\u06f7", "integer"), "-17")
        self.assertEqual(normalize_short_answer("\u0660", "integer"), "0")

    def test_integer_rejects_extracting_digits(self):
        for bad in ("Answer:17", "17.0", "17\n17", "17 apples", "1\u0667", "+17",
                    "017", "\u0660\u0661\u0667", "-0", "−17", "１７", "17\u200b", "\u00a017",
                    '{"answer":17}', "8 and 17", "①⑦"):
            with self.subTest(bad=bad):
                self.assertIsNone(normalize_short_answer(bad, "integer"))

    def test_choice_grammar(self):
        for raw in ("B", "b", " b\t"):
            self.assertEqual(normalize_short_answer(raw, "choice"), "B")
        for bad in ("B.", "(B)", "A or B", "B\nA", "Ｂ", "Β", "\u0623", "B\u200f"):
            self.assertIsNone(normalize_short_answer(bad, "choice"))

    def test_non_text_invalid_utf8_and_limits(self):
        for raw in (None, 17, True, "", " ", "\ud800", "1" * 65, "\u0661" * 33):
            self.assertIsNone(normalize_short_answer(raw, "integer"))

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            normalize_short_answer("B", "boolean")

    def test_valid_incorrect_distinguished_from_malformed(self):
        valid = score_task(TASKS[0], task_row("m-ar", "18"))
        invalid = score_task(TASKS[0], task_row("m-ar", "18 or 17"))
        self.assertEqual(valid, {"outcome": "incorrect", "score": 0, "normalized_output": "18"})
        self.assertEqual(invalid, {"outcome": "invalid", "score": 0, "normalized_output": None})

    def test_correct_answer_at_budget_stop_scores_zero(self):
        for stop in ("max_new_tokens", "context_limit"):
            result = score_task(TASKS[0], task_row("m-ar", "17", status="incomplete", stop=stop))
            self.assertEqual(result["score"], 0)
            self.assertEqual(result["outcome"], "incomplete")

    def test_stop_protocol_mismatch_rejected(self):
        for status, stop in (("completed", None), ("incomplete", "eos"), ("failed", "eos"),
                             ("timeout", "context_limit"), ("unknown", None), ("invalid", "fake")):
            with self.assertRaises(ValueError):
                score_task(TASKS[0], task_row("m-ar", status=status, stop=stop))

    def test_trusted_expected_canonical(self):
        prompt = dict(TASKS[0], expected="\u0661\u0667")
        with self.assertRaises(ValueError):
            score_task(prompt, task_row("m-ar", "\u0661\u0667"))

    def test_expected_cannot_be_changed_by_run(self):
        with self.assertRaises(ValueError):
            score_task(TASKS[0], task_row("m-ar", "18", expected="18"))


class TestTaskAccounting(unittest.TestCase):
    def test_fixed_denominator_missing_invalid_and_failure(self):
        report = tasks([
            task_row("m-ar", "\u0661\u0667"),
            task_row("m-en", "17; done"),
            task_row("r-ar", None, status="failed", stop=None),
        ])
        s = report["methods"]["old"]["overall"]
        self.assertEqual((s["expected"], s["observed"], s["correct"], s["invalid"],
                          s["failed"], s["missing"], s["accuracy"]), (4, 3, 1, 1, 1, 1, 0.25))
        self.assertEqual(s["coverage"], 0.75)
        self.assertEqual(s["valid_coverage"], 0.25)
        self.assertEqual(s["engine_completed"], 2)
        self.assertEqual(s["stop_reasons"], {"eos": 2})
        self.assertEqual(s["no_stop_reason"], 2)

    def test_empty_ledger_is_not_empty_denominator(self):
        s = tasks([])["methods"]["old"]["overall"]
        self.assertEqual(s["missing"], len(TASKS))
        self.assertEqual(s["accuracy"], 0)
        self.assertEqual(s["coverage"], 0)

    def test_expected_slot_cartesian_product(self):
        report = tasks([task_row("m-ar", sample_index=1)],
                       methods=("old", "new"), samples_per_prompt=2)
        self.assertEqual(len(report["slot_outcomes"]), 16)
        self.assertEqual(report["methods"]["old"]["overall"]["accuracy"], 1 / 8)
        self.assertEqual(report["methods"]["new"]["overall"]["missing"], 8)
        self.assertEqual(report["methods"]["old"]["by_sample_index"]["0"]["missing"], 4)

    def test_language_category_and_group_buckets(self):
        report = tasks([task_row("m-ar"), task_row("m-en"), task_row("r-ar", "B"),
                        task_row("r-en", "A")])["methods"]["old"]
        self.assertEqual(report["overall"]["accuracy"], 0.75)
        self.assertEqual(report["by_language"]["ar"]["accuracy"], 1)
        self.assertEqual(report["by_language"]["en"]["accuracy"], 0.5)
        self.assertEqual(report["by_category"]["math"]["accuracy"], 1)
        self.assertEqual(report["by_group"]["r"]["accuracy"], 0.5)
        self.assertEqual(report["groups_all_slots_correct"], 1)
        self.assertEqual(report["expected_groups"], 2)

    def test_duplicate_unknown_slot_invalid_seed_rejected(self):
        row = task_row("m-ar")
        for rows in ([row, row], [task_row("fake")], [task_row("m-ar", model="fake")],
                     [task_row("m-ar", sample_index=-1)], [task_row("m-ar", sample_index=True)],
                     [task_row("m-ar", seed=True)], [task_row("m-ar", seed=2**63)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                tasks(rows)

    def test_paired_seed_mismatch(self):
        with self.assertRaises(ValueError):
            tasks([task_row("m-ar"), task_row("m-ar", model="new", seed=9)],
                  methods=("old", "new"))

    def test_claimed_score_or_metadata_rejected(self):
        for row in (task_row("m-ar", score=0), task_row("m-ar", score=True),
                    task_row("m-ar", outcome="incorrect"), task_row("m-ar", language="en"),
                    task_row("m-ar", group_id="r"), task_row("m-ar", normalized_output="18")):
            with self.assertRaises(ValueError):
                tasks([row])

    def test_group_integrity_rejected(self):
        for prompts in ([], TASKS[:-1], TASKS + TASKS[:1],
                        TASKS[:1] + [dict(TASKS[1], language="ar")] + TASKS[2:],
                        TASKS[:1] + [dict(TASKS[1], category="boundary")] + TASKS[2:],
                        TASKS[:1] + [dict(TASKS[1], expected="18")] + TASKS[2:]):
            with self.assertRaises(ValueError):
                summarize_task_runs(prompts, [], methods=("old",))

    def test_invalid_configuration(self):
        for kwargs in ({"methods": "old"}, {"methods": ["old", "old"]},
                       {"methods": []}, {"samples_per_prompt": True},
                       {"bootstrap_replicates": 0}, {"bootstrap_seed": -1},
                       {"contrasts": [("old", "old")]}, {"contrasts": [("old", "new")]}):
            with self.assertRaises(ValueError):
                tasks([], **kwargs)

    def test_group_bootstrap_known_interval_and_pair_counts(self):
        # group m moves fully from wrong to right, and group r is fixed.
        rows = [task_row("m-ar", "18"), task_row("m-en", "19"),
                task_row("m-ar", model="new"), task_row("m-en", model="new"),
                task_row("r-ar", "B"), task_row("r-ar", "B", model="new")]
        params = dict(methods=("old", "new"), contrasts=(("old", "new"),),
                      bootstrap_seed=12, bootstrap_replicates=1000)
        report = tasks(rows, **params)
        pair = report["paired"]["old->new"]
        self.assertEqual((pair["both_wrong"], pair["improved"], pair["regressed"],
                          pair["both_correct"], pair["delta_accuracy"]), (1, 2, 0, 1, 0.5))
        self.assertEqual(pair["bootstrap"]["groups"], 2)
        self.assertEqual(pair["bootstrap"]["lower"], 0.0)
        self.assertEqual(pair["bootstrap"]["upper"], 1.0)
        self.assertEqual(pair["by_language"]["en"]["delta_accuracy"], 0.5)
        # the same input in another order does not change the report or RNG.
        self.assertEqual(report, tasks(reversed(rows), **params))

    def test_all_failure_types_retained(self):
        report = tasks([
            task_row("m-ar", None, status="timeout", stop=None),
            task_row("m-en", None, status="failed", stop=None),
            task_row("r-ar", "B", status="incomplete", stop="context_limit"),
            task_row("r-en", None, status="invalid", stop="eos"),
        ])["methods"]["old"]["overall"]
        for status in ("timeout", "failed", "incomplete", "invalid"):
            self.assertEqual(report[status], 1)
        self.assertEqual(report["observed"], 4)
        self.assertEqual(report["valid_coverage"], 0)
        self.assertEqual(report["accuracy"], 0)


class TestNLLAggregation(unittest.TestCase):
    def test_weighted_nll_and_content_only_bpb_hand_calculation(self):
        rows = [text_row("a-ar", 3, 2), text_row("a-en", 12, 10),
                text_row("b-ar", 4, 3), text_row("b-en", 3, 1)]
        s = texts(rows)["methods"]["old"]
        o = s["overall"]
        # a total of 14 targets, NLL 22, 19 bytes (6+5+6+2), content NLL 16.
        self.assertEqual(o["target_count"], 14)
        self.assertEqual(o["sum_nll"], 22)
        self.assertAlmostEqual(o["mean_nll"], 22 / 14)
        self.assertAlmostEqual(o["perplexity"], math.exp(22 / 14))
        self.assertNotAlmostEqual(o["perplexity"], sum(math.exp(r["sum_nll"] / r["target_count"])
                                                         for r in rows) / len(rows))
        self.assertEqual(o["content_target_count"], 10)
        self.assertEqual(o["content_sum_nll"], 16)
        self.assertEqual(o["utf8_bytes"], 19)
        self.assertAlmostEqual(o["bits_per_byte"], 16 / 19 / math.log(2))
        self.assertEqual(s["by_language"]["ar"]["target_count"], 5)
        self.assertEqual(s["by_language"]["en"]["sum_nll"], 15)
        self.assertEqual(o["expected_target_count"], 14)
        self.assertTrue(o["complete_denominator"])

    def test_missing_passage_suppresses_full_ppl(self):
        rows = [text_row("a-ar"), text_row("a-en")]
        s = texts(rows)["methods"]["old"]["overall"]
        self.assertEqual(s["missing"], 2)
        self.assertEqual(s["coverage"], 0.5)
        self.assertEqual(s["valid_coverage"], 0.5)
        self.assertFalse(s["complete_denominator"])
        self.assertIsNone(s["perplexity"])
        self.assertEqual(s["expected_target_count"], 14)
        self.assertEqual(s["observed_target_count"], 9)
        self.assertAlmostEqual(s["observed_subset"]["perplexity"], math.exp(6 / 9))

    def test_unbound_targets_suppress_full_ppl_even_if_all_passages(self):
        report = texts([text_row(t["id"]) for t in TEXTS], expected_target_counts=None)
        s = report["methods"]["old"]["overall"]
        self.assertFalse(report["protocol"]["expected_target_counts_bound"])
        self.assertFalse(s["complete_denominator"])
        self.assertIsNone(s["perplexity"])
        self.assertIsNone(s["expected_target_count"])
        self.assertGreater(s["observed_subset"]["perplexity"], 1)

    def test_disallowed_partial_scores_and_missing_fields(self):
        r = text_row("a-ar")
        for changes in ({"status": "failed"}, {"status": "incomplete"},
                        {"sum_nll": None}, {"content_target_count": 1},
                        {"utf8_bytes": 3}, {"target_count": True}, {"content_target_count": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                texts([r | changes])

    def test_invalid_nll_rejected(self):
        r = text_row("a-ar")
        for changes in ({"sum_nll": math.nan}, {"content_sum_nll": math.inf},
                        {"sum_nll": -1}, {"content_sum_nll": -1},
                        {"content_sum_nll": 4}, {"sum_nll": True}, {"sum_nll": 10**1000}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                texts([r | changes])

    def test_frozen_target_denominator_checked(self):
        r = text_row("a-ar") | {"target_count": 2, "content_target_count": 1}
        with self.assertRaises(ValueError):
            texts([r])
        with self.assertRaises(ValueError):
            texts([], expected_target_counts={"a-ar": 3})
        with self.assertRaises(ValueError):
            texts([], expected_target_counts=COUNTS | {"a-ar": True})
        with self.assertRaises(ValueError):
            texts([], expected_target_counts=COUNTS | {"a-ar": 99})

    def test_method_target_denominators_match_when_unbound(self):
        a = text_row("a-ar")
        b = text_row("a-ar", model="new") | {"target_count": 2, "content_target_count": 1}
        with self.assertRaises(ValueError):
            texts([a, b], methods=("old", "new"), expected_target_counts=None)

    def test_unknown_or_duplicate_rows_rejected(self):
        r = text_row("a-ar")
        for rows in ([r, r], [r | {"id": "unknown"}], [r | {"model_name": "fake"}],
                     [r | {"language": "en"}], [r | {"status": "bad"}]):
            with self.assertRaises(ValueError):
                texts(rows)

    def test_failures_counted_and_full_metrics_null(self):
        s = texts([
            {"model_name": "old", "id": "a-ar", "status": "failed"},
            {"model_name": "old", "id": "a-en", "status": "timeout"},
            {"model_name": "old", "id": "b-ar", "status": "invalid"},
            {"model_name": "old", "id": "b-en", "status": "incomplete"},
        ])["methods"]["old"]["overall"]
        self.assertEqual(s["coverage"], 1)
        self.assertEqual(s["valid_coverage"], 0)
        self.assertIsNone(s["observed_subset"])
        for key in ("failed", "timeout", "invalid", "incomplete"):
            self.assertEqual(s[key], 1)

    def test_ppl_overflow_null_and_json_strict(self):
        report = texts([text_row(t["id"], 800 * COUNTS[t["id"]], 700 * COUNTS[t["id"]])
                        for t in TEXTS])
        s = report["methods"]["old"]["overall"]
        self.assertEqual(s["mean_nll"], 800.0)
        self.assertIsNone(s["perplexity"])
        self.assertTrue(s["perplexity_overflow"])
        # no NaN/Infinity in the output.
        json.dumps(report, allow_nan=False)

    def test_order_invariance(self):
        rows = [text_row(t["id"], i + 3.5, i + 1.25) for i, t in enumerate(TEXTS)]
        self.assertEqual(texts(rows), texts(reversed(rows)))

    def test_non_bilingual_texts_rejected(self):
        with self.assertRaises(ValueError):
            summarize_language_model(TEXTS[:-1], [], methods=("old",))
        with self.assertRaises(ValueError):
            summarize_language_model([], [], methods=("old",))


if __name__ == "__main__":
    unittest.main()
