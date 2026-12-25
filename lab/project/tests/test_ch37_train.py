"""CH37: checking the gradient, the coverage and the restore; one real smoke training for the whole class."""
import dataclasses
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from arabic_llm.capstone_data import prepare_capstone_data
from arabic_llm.capstone_train import (
    build_plan, restore_smoke, train_smoke,
)
from arabic_llm.checkpoint_io import read_checkpoint, write_checkpoint
from arabic_llm.model_budget import parameter_counts
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.training_checkpoint import DataCursor, fingerprint_windows
from arabic_llm.tokenizer import ByteBPETokenizer


class TestCH37Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.prepared = prepare_capstone_data(cls.root / "prepared")
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        cls.addClassCleanup(torch.use_deterministic_algorithms,
                            old_deterministic, warn_only=old_warn_only)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=False)
        cls.checkpoint = cls.root / "smoke.ckpt"
        # watch every real call to the tokenizer during planning, training and evaluation.
        blocked = {d.text for d in cls.prepared.frozen_data.splits["test"]}
        seen = []
        original_encode = ByteBPETokenizer.encode
        def monitored(tokenizer, text, **kwargs):
            if text in blocked:
                raise AssertionError("test document encoded during smoke training")
            seen.append(text)
            return original_encode(tokenizer, text, **kwargs)
        with patch.object(ByteBPETokenizer, "encode", monitored):
            cls.plan = build_plan(cls.prepared)
            cls.trained = train_smoke(cls.plan, cls.checkpoint)
        cls.encoded_texts = set(seen)
        cls.report = cls.trained.report
        cls.restored = restore_smoke(cls.plan, cls.checkpoint,
                                     expected_sha256=cls.report["checkpoint_sha256"])

    def test_plan_rebuild_and_target_coverage(self):
        again = build_plan(self.prepared)
        self.assertEqual(again.binding, self.plan.binding)
        self.assertEqual(again.epoch_stats, self.plan.epoch_stats)
        sha, counts = fingerprint_windows(self.plan.windows)
        self.assertEqual(sha, self.plan.binding.order_sha256)
        self.assertEqual(counts, self.plan.binding.windows_per_epoch)
        for epoch in self.plan.windows:
            self.assertEqual(sum(b.target_count for w in epoch for b in w),
                             self.plan.train.target_count)
            self.assertTrue(all(b.split == "train" for w in epoch for b in w))
        self.assertEqual(self.plan.val.split, "val")

    def test_update_and_cursor_accounting(self):
        r = self.report
        self.assertEqual(r["initialization"], "random; no historical weights loaded")
        self.assertEqual(r["historical_weights_loaded"], 0)
        self.assertEqual(r["test_tokens_encoded"], 0)
        self.assertEqual(r["test_model_forwards"], 0)
        expected = {d.text for s in ("train", "val")
                    for d in self.prepared.frozen_data.splits[s]}
        self.assertEqual(self.encoded_texts, expected)
        self.assertEqual(r["cursor"], {"epoch": 2, "next_window": 0})
        self.assertEqual(r["attempted_windows"], r["successful_updates"])
        self.assertEqual(r["successful_updates"], sum(r["windows_per_epoch"]))
        self.assertEqual(r["trained_targets"], 2 * r["train_targets_per_epoch"])
        previous = {"epoch": 0, "next_window": 0}
        for i, w in enumerate(r["windows"], start=1):
            self.assertEqual(w["attempt"], i)
            self.assertEqual(w["update"], i)
            self.assertFalse(w["skipped"])
            self.assertEqual(w["cursor_before"], previous)
            previous = w["cursor_after"]
            self.assertLessEqual(w["clipped_grad_norm"], 1.0 + 1e-6)
            self.assertAlmostEqual(w["mean_nll"], w["sum_nll"] / w["target_count"])
        self.assertEqual(previous, r["cursor"])

    def test_fixed_weight_train_and_val_metrics(self):
        observations = self.report["observations"]
        self.assertEqual([x["epoch"] for x in observations], [0, 1, 2])
        for x in observations:
            for s, ds in (("train", self.plan.train), ("val", self.plan.val)):
                m = x[s]
                self.assertEqual(m["target_count"], ds.target_count)
                self.assertAlmostEqual(m["mean_nll"], m["sum_nll"] / m["target_count"])
                self.assertAlmostEqual(m["perplexity"], math.exp(m["mean_nll"]))
                self.assertEqual(sum(v["target_count"] for v in m["by_language"].values()),
                                 m["target_count"])
                bpb = m["content_bpb"]
                self.assertGreater(bpb["utf8_bytes"], 0)
                self.assertAlmostEqual(bpb["bits_per_byte"],
                                       bpb["sum_nll"] / bpb["utf8_bytes"] / math.log(2))
                self.assertEqual(m["fingerprint"], observations[0][s]["fingerprint"])

    def test_random_initialization_and_restoration(self):
        r = self.report
        self.assertNotEqual(r["initial_model_sha256"], r["final_model_sha256"])
        self.assertEqual(r["parameters"], parameter_counts(self.prepared.profile)["total"])
        self.assertEqual(model_digest(self.trained.model), r["final_model_sha256"])
        model = self.restored.engine.model
        self.assertEqual(model_digest(model), r["final_model_sha256"])
        self.assertEqual(self.restored.cursor, DataCursor(2, 0))
        self.assertIs(model.token_embedding.weight, model.lm_head_weight)
        self.assertTrue(all(not m.training for m in model.modules()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        count = self.report["successful_updates"]
        self.assertTrue(all(v["step"] == count for v in self.restored.engine.optimizer.state.values()))

    def test_sha_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            restore_smoke(self.plan, self.checkpoint, expected_sha256="0" * 64)

    def test_changed_binding_rejected(self):
        bad = dataclasses.replace(self.plan.binding, run_sha256="0" * 64)
        plan = dataclasses.replace(self.plan, binding=bad)
        with self.assertRaisesRegex(ValueError, "run contract changed"):
            restore_smoke(plan, self.checkpoint)

    def test_changed_window_order_rejected(self):
        # changing the number of windows is enough to break the plan's fingerprint, even without touching the weight.
        windows = self.plan.windows + (self.plan.windows[0],)
        plan = dataclasses.replace(self.plan, windows=windows)
        with self.assertRaisesRegex(ValueError, "window order or content"):
            restore_smoke(plan, self.checkpoint)

    def test_changed_run_settings_inside_checkpoint_rejected(self):
        metadata, tensors = read_checkpoint(self.checkpoint)
        metadata["engine"]["max_grad_norm"] = 0.75
        modified = self.root / "altered.ckpt"
        write_checkpoint(modified, metadata, tensors)
        # a structurally sound change in CH21 that does not match the CH37 contract.
        with self.assertRaisesRegex(ValueError, "training settings"):
            restore_smoke(self.plan, modified)

    def test_does_not_overwrite_existing_checkpoint(self):
        with self.assertRaises(FileExistsError):
            train_smoke(self.plan, self.checkpoint)
        self.assertEqual(model_digest(self.restored.engine.model),
                         self.report["final_model_sha256"])


if __name__ == "__main__":
    unittest.main()
