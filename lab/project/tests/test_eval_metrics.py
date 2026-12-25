"""CH29: independent tests on synthetic data, with no use of the test set."""
from copy import deepcopy
from unittest import TestCase
import random

from arabic_llm.eval_metrics import REASONS, STOP_REASONS, summarize_comparison


# group A: an improvement of two/eight samples; group B: a similar decline.
FIXTURE = (
    ("ar1", "a", "ar", (0, 0, 1, 0, 0), (1, 1, 1, 1, 0)),
    ("en1", "a", "en", (0, 1, 0, 0, 0), (0, 1, 0, 0, 0)),
    ("ar2", "b", "ar", (1, 1, 1, 1, 0), (0, 1, 0, 0, 0)),
    ("en2", "b", "en", (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
)


def fixture(split="train"):
    prompts, rows = [], []
    for j, (rid, gid, lang, before, after) in enumerate(FIXTURE):
        metadata = {"id": rid, "group_id": gid, "language": lang, "split": split}
        prompts.append(metadata)
        for model, rewards in (("base", before), ("sft", after)):
            for i, reward in enumerate(rewards):
                reason = "correct" if reward == 1 else "incorrect"
                generated = [49, 258] if reward == 1 else [48, 258]
                rows.append({
                    **metadata, "method": "greedy" if i == 0 else "sample",
                    "model": model, "sample_index": i, "seed": j * 5 + i,
                    "reward": reward, "reason": reason,
                    "generated_ids": generated, "stop_reason": "eos",
                })
    return prompts, rows


class EvaluationMetricsTests(TestCase):
    def setUp(self):
        self.prompts, self.rows = fixture()

    def summary(self, rows=None, prompts=None, **kwargs):
        if rows is None:
            rows = self.rows
        if prompts is None:
            prompts = self.prompts
        args = {
            "model_names": ("base", "sft"),
            "contrasts": (("base", "sft"),),
            "bootstrap_replicates": 200,
            "bootstrap_seed": 123,
        }
        return summarize_comparison(rows, expected_prompts=prompts, **(args | kwargs))

    def test_exact_denominators_and_pass_at_four(self):
        actual = self.summary()
        s = actual["models"]["base"]["train"]
        self.assertEqual(s["prompt_count"], 4)
        self.assertEqual(s["group_count"], 2)
        self.assertEqual(s["greedy"]["total"], 4)
        self.assertEqual(s["greedy"]["successes"], 1)
        self.assertEqual(s["sample"]["total"], 16)
        self.assertEqual(s["sample"]["successes"], 5)
        self.assertEqual(s["sample"]["mean_reward"], 5 / 16)
        self.assertEqual(s["pass_at_k"],
                         {"success_prompts": 3, "total_prompts": 4, "rate": .75, "k": 4})
        # several successful answers do not mean more successful prompts.
        self.assertEqual(s["languages"]["ar"]["sample"]["successes"], 4)
        self.assertEqual(s["languages"]["en"]["sample"]["successes"], 1)
        self.assertEqual(s["languages"]["en"]["pass_at_k"]["rate"], .5)
        self.assertFalse(actual["protocol"]["model_selection"])
        self.assertFalse(actual["protocol"]["split_pooling"])

    def test_all_reason_stop_bins_and_token_cost(self):
        target = next(r for r in self.rows if r["model"] == "base" and
                      r["id"] == "en2" and r["sample_index"] == 4)
        target.update(reason="incomplete", stop_reason="max_new_tokens",
                      generated_ids=[48] * 8)
        sample = self.summary()["models"]["base"]["train"]["sample"]
        self.assertEqual(set(sample["reason_counts"]), set(REASONS))
        self.assertEqual(set(sample["stop_counts"]), set(STOP_REASONS))
        self.assertEqual(sample["reason_counts"]["incomplete"], 1)
        self.assertEqual(sample["reason_counts"]["malformed"], 0)
        self.assertEqual(sum(sample["reason_counts"].values()), 16)
        self.assertEqual(sample["eos_count"], 15)
        self.assertEqual(sample["truncated_count"], 1)
        self.assertEqual(sample["generated_token_count"], 38)
        self.assertEqual(sample["mean_generated_tokens"], 38 / 16)

    def test_pairing_exact_and_balanced_cluster_bootstrap(self):
        paired = self.summary()["paired"]["base->sft"]["train"]
        sample = paired["sample"]
        self.assertEqual([sample[k] for k in
                         ("total", "both_correct", "both_wrong", "improved", "regressed")],
                         [16, 3, 9, 2, 2])
        self.assertEqual(sample["delta_rate"], 0)
        self.assertEqual(sample["same_generated_ids"], 12)
        self.assertEqual(sample["different_generated_ids"], 4)
        self.assertEqual(sample["mean_reward_before"], sample["mean_reward_after"])
        confidence = sample["cluster_bootstrap"]
        self.assertEqual(confidence["groups"], 2)
        self.assertEqual(confidence["lower"], -.25)
        self.assertEqual(confidence["upper"], .25)
        self.assertTrue(confidence["descriptive_only"])
        g = paired["greedy"]
        self.assertEqual((g["improved"], g["regressed"], g["delta_rate"]), (1, 1, 0))
        p = paired["pass_at_k"]
        self.assertEqual((p["both_correct"], p["both_wrong"], p["improved"], p["regressed"]),
                         (3, 1, 0, 0))
        self.assertNotIn("same_generated_ids", p)
        details = next(r for r in paired["prompts"] if r["id"] == "ar1")
        self.assertEqual(details["sample_successes_before"], 1)
        self.assertEqual(details["sample_successes_after"], 3)
        self.assertEqual(details["sample_delta_rate"], .5)
        self.assertEqual(details["sample_improved"], 2)

    def test_shuffle_independence_and_no_random_mutation(self):
        state = random.getstate()
        result = self.summary()
        local_rng = random.Random(999)
        shuffled_prompts, shuffled_rows = deepcopy(self.prompts), deepcopy(self.rows)
        local_rng.shuffle(shuffled_prompts)
        local_rng.shuffle(shuffled_rows)
        self.assertEqual(result, self.summary(shuffled_rows, shuffled_prompts))
        self.assertEqual(random.getstate(), state)

    def test_all_zero_cannot_select_or_hide_failures(self):
        for r in self.rows:
            r.update(reward=0, reason="malformed", generated_ids=[32, 258])
        s = self.summary()
        for model in ("base", "sft"):
            m = s["models"][model]["train"]
            self.assertEqual(m["greedy"]["successes"], 0)
            self.assertEqual(m["sample"]["successes"], 0)
            self.assertEqual(m["sample"]["reason_counts"]["malformed"], 16)
            self.assertEqual(m["pass_at_k"]["rate"], 0)
        p = s["paired"]["base->sft"]["train"]["sample"]
        self.assertEqual(p["both_wrong"], 16)
        self.assertEqual(p["same_generated_ids"], 16)
        self.assertEqual([p["cluster_bootstrap"]["lower"], p["cluster_bootstrap"]["upper"]], [0, 0])

    def test_split_independence_no_pooled_metric(self):
        train_prompts, train_rows = fixture()
        val_prompts, val_rows = fixture("val")
        for r in val_prompts + val_rows:
            r["id"] = "v-" + r["id"]
            r["group_id"] = "v-" + r["group_id"]
            if "reward" in r:
                r.update(reward=0, reason="incorrect")
        s = self.summary(train_rows + val_rows, train_prompts + val_prompts)
        self.assertEqual(set(s["models"]["base"]), {"train", "val"})
        self.assertEqual(s["models"]["base"]["train"]["sample"]["successes"], 5)
        self.assertEqual(s["models"]["base"]["val"]["sample"]["successes"], 0)

    def test_missing_or_duplicate_rollouts_fail(self):
        for rows in (self.rows[:-1], [], self.rows + [self.rows[0]]):
            with self.subTest(rows=len(rows)), self.assertRaisesRegex(ValueError, "rollout"):
                self.summary(rows=rows)

    def test_unknown_or_tampered_row_fields_fail(self):
        edits = (
            {"id": "unregistered"}, {"model": "unknown"}, {"split": "val"},
            {"group_id": "b"}, {"language": "en"}, {"sample_index": True},
            {"sample_index": 5}, {"method": "sample"},
            {"seed": -1}, {"seed": True}, {"reward": True}, {"reward": 2},
            {"reason": "made-up"}, {"reason": "correct"}, {"stop_reason": "unknown"},
            {"stop_reason": "context_limit"}, {"generated_ids": [False]},
            {"generated_ids": None},
        )
        for edit in edits:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                rows[0].update(edit)
                self.summary(rows=rows)

    def test_paired_seed_mismatch_detected(self):
        rows = deepcopy(self.rows)
        # two samples with matching IDs and order, but the seed differs between the two models.
        target = next(r for r in rows if r["id"] == "ar1" and r["model"] == "sft"
                      and r["sample_index"] == 1)
        target["seed"] += 99
        with self.assertRaisesRegex(ValueError, "paired seed mismatch"):
            self.summary(rows=rows)

    def test_invalid_trusted_prompt_table_fails(self):
        for prompts in ([], self.prompts[:-1], self.prompts + [self.prompts[0]]):
            with self.subTest(prompts=len(prompts)), self.assertRaises(ValueError):
                self.summary(prompts=prompts)
        cross = deepcopy(self.prompts)
        cross[1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            self.summary(prompts=cross)
        duplicate_lang = deepcopy(self.prompts)
        duplicate_lang[1]["language"] = "ar"
        with self.assertRaisesRegex(ValueError, "duplicate language"):
            self.summary(prompts=duplicate_lang)

    def test_invalid_protocol_fail_closed(self):
        for kwargs in (
            {"model_names": ("base", "base")}, {"model_names": "base"},
            {"contrasts": (("base", "base"),)}, {"contrasts": (("base", "other"),)},
            {"contrasts": (("base", "sft"), ("base", "sft"))},
            {"bootstrap_replicates": 0}, {"bootstrap_replicates": False},
            {"bootstrap_seed": -1}, {"samples_per_prompt": 0},
            {"samples_per_prompt": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.summary(**kwargs)

    def test_no_contrast_and_nonfour_samples_are_explicit(self):
        rows = [r for r in self.rows if r["sample_index"] <= 2]
        s = self.summary(rows=rows, samples_per_prompt=2, contrasts=())
        self.assertEqual(s["paired"], {})
        p = s["models"]["base"]["train"]
        self.assertEqual(p["sample"]["total"], 8)
        self.assertEqual(p["pass_at_k"]["k"], 2)
