"""CH22: tests of the weighting, the limits, BPB and the diagnostic warnings."""
from dataclasses import asdict, replace
from pathlib import Path
from unittest import TestCase, mock
import math

import torch
from torch.nn.functional import cross_entropy

from arabic_llm.accumulation import WindowMetrics
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import chunk_content_ids, collate_packed_rows, pack_segments
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.pretrain_steps import evaluate_packed
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.training_diagnostics import (
    ContentBPB, EpochObservation, EvaluationMetrics, TokenMetrics, diagnose_epochs,
    estimate_training_flops, evaluate_split, summarize_windows,
)


ROOT = Path(__file__).resolve().parents[1]


def window(attempt=1, update=1, n=10, mean=2.0, norm=0.4, post=None):
    return WindowMetrics(attempt, update, 0.001, 2, 2, n, n * mean, mean,
                         norm, norm if post is None else post, 1., 1., False, None)


def skip(attempt=1, complete=False, reason="forward/backward: nonfinite loss"):
    return WindowMetrics(attempt, None, .001, 2, 2 if complete else 1, 7,
                         70. if complete else None, 10. if complete else None,
                         None, None, 1., 1., True, reason)


def eval_m(split, mean, *, count=10, fingerprint=None):
    return EvaluationMetrics(count, mean * count, split, 1, {},
                             fingerprint or ("a" if split == "train" else "b") * 64)


def epoch(i, train, val):
    return EpochObservation(i, eval_m("train", train), eval_m("val", val))


class WindowDiagnosticsTests(TestCase):
    def test_weighted_not_mean_of_means(self):
        s = summarize_windows([window(n=5, mean=1.), window(2, 2, n=15, mean=3.)])
        self.assertEqual(s.target_count, 20)
        self.assertEqual(s.sum_nll, 50.)
        self.assertEqual(s.mean_nll, 2.5)
        self.assertAlmostEqual(s.perplexity, math.exp(2.5))
        self.assertEqual(s.clip_rate, 0.)

    def test_skips_excluded_but_observed(self):
        s = summarize_windows([window(), skip(2, complete=True), skip(3),
                               window(4, 2, n=4, mean=1.)])
        self.assertEqual((s.attempted_windows, s.successful_updates, s.skipped_windows), (4, 2, 2))
        self.assertEqual((s.target_count, s.updated_target_count, s.skipped_target_count), (28, 14, 14))
        self.assertEqual((s.observed_nll_windows, s.observed_target_count), (3, 21))
        self.assertEqual((s.processed_micro_batches, s.micro_batches), (7, 8))
        self.assertEqual(s.nonfinite_skips, 2)
        self.assertEqual(s.sum_nll, 24.)
        self.assertAlmostEqual(s.mean_nll, 24 / 14)

    def test_all_skipped_undefined_success_metrics(self):
        s = summarize_windows([skip(), skip(2, complete=True, reason="invalid NLL")])
        self.assertEqual(s.nonfinite_skips, 1)
        self.assertEqual(s.skipped_windows, 2)
        self.assertEqual(s.sum_nll, 0.)
        for name in ("mean_nll", "perplexity", "clip_rate", "grad_norm_mean", "first_update"):
            self.assertIsNone(getattr(s, name))

    def test_clip_rate_and_norms(self):
        s = summarize_windows([window(norm=2., post=1.), window(2, 2, norm=.5)],
                              max_grad_norm=1.)
        self.assertEqual(s.clip_rate, .5)
        self.assertEqual(s.clipped_windows, 1)
        self.assertEqual((s.grad_norm_first, s.grad_norm_last), (2., .5))
        self.assertEqual((s.grad_norm_min, s.grad_norm_max, s.grad_norm_mean), (.5, 2., 1.25))

    def test_contiguous_resume_indices(self):
        s = summarize_windows([window(8, 6), skip(9), window(10, 7)])
        self.assertEqual((s.first_attempt, s.last_attempt, s.first_update, s.last_update), (8, 10, 6, 7))

    def test_reject_attempt_gap(self):
        with self.assertRaisesRegex(ValueError, "attempt indices"):
            summarize_windows([window(), window(3, 2)])

    def test_reject_update_gap(self):
        with self.assertRaisesRegex(ValueError, "update indices"):
            summarize_windows([window(5, 1), window(6, 3)])

    def test_reject_bad_mean(self):
        with self.assertRaisesRegex(ValueError, "mean NLL"):
            summarize_windows([replace(window(), mean_nll=7.)])

    def test_reject_unexpected_clip(self):
        with self.assertRaisesRegex(ValueError, "clipping"):
            summarize_windows([window(norm=1., post=.5)])

    def test_reject_bad_clip_config_norm(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            summarize_windows([window(norm=1.5, post=1.3)], max_grad_norm=1.)

    def test_reject_nonfinite_window_fields(self):
        for name in ("lr", "sum_nll", "grad_norm", "scale_before"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize_windows([replace(window(), **{name: float("nan")})])

    def test_reject_partial_success_and_invalid_counts(self):
        for bad in (replace(window(), processed_micro_batches=1),
                    replace(window(), target_count=True),
                    replace(skip(), update=1), replace(skip(), skip_reason=None)):
            with self.assertRaises(ValueError):
                summarize_windows([bad])

    def test_reject_empty_and_bad_threshold(self):
        with self.assertRaises(ValueError):
            summarize_windows([])
        for bad in (0, -1, True, float("inf")):
            with self.assertRaises(ValueError):
                summarize_windows([window()], max_grad_norm=bad)

    def test_token_metrics_and_overflow(self):
        self.assertEqual(TokenMetrics(2, 0.).perplexity, 1.)
        for count, loss in ((0, 0.), (True, 1.), (5, -1.), (5, float("inf"))):
            with self.assertRaises(ValueError):
                TokenMetrics(count, loss)
        with self.assertRaises(FloatingPointError):
            TokenMetrics(1, 1000.)

    def test_flops_heuristic_integer_and_validation(self):
        self.assertEqual(estimate_training_flops(100, 20), 12000)
        self.assertEqual(estimate_training_flops(100, 0), 0)
        for p, d in ((0, 3), (True, 4), (5, -1)):
            with self.assertRaises(ValueError):
                estimate_training_flops(p, d)


class EpochDiagnosisTests(TestCase):
    def test_earliest_validation_tie(self):
        d = diagnose_epochs([epoch(0, 3., 4.), epoch(1, 2., 2.), epoch(2, 1.5, 2.)])
        self.assertEqual((d.best_epoch, d.best_val_nll), (1, 2.))
        self.assertFalse(d.overfit_warning)

    def test_streak_warns_only_after_patience(self):
        rows = [epoch(0, 3., 4.), epoch(1, 2., 2.), epoch(2, 1., 3.), epoch(3, .8, 3.2)]
        self.assertFalse(diagnose_epochs(rows[:-1], min_delta=.1).overfit_warning)
        result = diagnose_epochs(rows, min_delta=.1)
        self.assertTrue(result.overfit_warning)
        self.assertEqual(result.warning_epochs, (2, 3))
        self.assertEqual(result.best_epoch, 1)

    def test_tolerance_and_declining_train_required(self):
        rows = [epoch(0, 3., 3.), epoch(1, 4., 4.), epoch(2, 2., 3.01)]
        self.assertFalse(diagnose_epochs(rows, patience=1, min_delta=.1).overfit_warning)

    def test_recovery_clears_warning(self):
        rows = [epoch(0, 3., 3.), epoch(1, 2., 4.), epoch(2, 1., 2.)]
        self.assertTrue(diagnose_epochs(rows[:-1], patience=1).overfit_warning)
        self.assertFalse(diagnose_epochs(rows, patience=1).overfit_warning)

    def test_fixed_evaluation_fingerprint(self):
        bad = EpochObservation(1, eval_m("train", 2., fingerprint="c" * 64), eval_m("val", 2.))
        with self.assertRaisesRegex(ValueError, "train evaluation set changed"):
            diagnose_epochs([epoch(0, 3., 3.), bad])

    def test_reject_epoch_holes_and_invalid_controls(self):
        with self.assertRaises(ValueError):
            diagnose_epochs([epoch(0, 2, 2), epoch(2, 1, 1)])
        for delta, patience in ((-1., 2), (.1, 0), (float("nan"), 2), (.1, True)):
            with self.assertRaises(ValueError):
                diagnose_epochs([epoch(0, 1, 2)], min_delta=delta, patience=patience)

    def test_reject_swapped_splits_and_baseline_windows(self):
        with self.assertRaises(ValueError):
            EpochObservation(1, eval_m("val", 2.), eval_m("train", 2.))
        with self.assertRaises(ValueError):
            EpochObservation(0, eval_m("train", 2.), eval_m("val", 2.), summarize_windows([window()]))


class EvaluationDiagnosticsTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ByteBPETokenizer.load(ROOT / "artifacts/tokenizer_ch02.json")
        cls.cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                    tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")

    def make(self):
        return PackedDecoderLM(self.cfg, seed=39, dtype=torch.float64)

    def batches(self, split="val", texts=None, *, chunk=3):
        if texts is None:
            texts = {"a": "\u0623\u0647\u0644\u064b\u0627", "b": "hello world"}
        segs = tuple(seg for doc_id, text in texts.items() for seg in chunk_content_ids(
            doc_id, self.tokenizer.encode(text), vocab_size=768, chunk_length=chunk, split=split))
        rows = pack_segments(segs, context_length=128, pack=False)
        return tuple(collate_packed_rows([r], vocab_size=768, max_context=128, split=split)
                     for r in rows)

    def test_evaluate_matches_reference_and_language_partition(self):
        batches = self.batches()
        model = self.make()
        result = evaluate_split(model, batches, "val", doc_languages={"a":"ar", "b":"en"})
        ref = evaluate_packed(model, batches)
        self.assertEqual(result.target_count, ref.target_count)
        self.assertAlmostEqual(result.mean_nll, ref.mean_nll, places=10)
        self.assertEqual(sum(x.target_count for x in result.by_language.values()), result.target_count)
        self.assertAlmostEqual(sum(x.sum_nll for x in result.by_language.values()), result.sum_nll)

    def test_fingerprint_independent_of_order_and_batching(self):
        batches = self.batches()
        model = self.make()
        first = evaluate_split(model, batches, "val")
        combined = collate_packed_rows([r for b in reversed(batches) for r in b.rows],
                                       vocab_size=768, max_context=128)
        second = evaluate_split(model, [combined], "val")
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertAlmostEqual(first.mean_nll, second.mean_nll, places=10)
        self.assertEqual(second.batches, 1)

    def test_fixed_eval_modes_and_gradients_restored(self):
        model = self.make()
        model.train()
        model.blocks[0].eval()
        modes = tuple(m.training for m in model.modules())
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        params = tuple(p.detach().clone() for p in model.parameters())
        grads = tuple(p.grad.clone() for p in model.parameters())
        original = model.forward_batch
        def forward(b):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(m.training for m in model.modules()))
            return original(b)
        with mock.patch.object(model, "forward_batch", side_effect=forward):
            result = evaluate_split(model, self.batches("train"), "train")
        self.assertEqual(result.split, "train")
        self.assertEqual(modes, tuple(m.training for m in model.modules()))
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), params)))
        self.assertTrue(all(torch.equal(p.grad, q) for p, q in zip(model.parameters(), grads)))

    def test_no_test_split(self):
        with self.assertRaisesRegex(ValueError, "not test"):
            evaluate_split(self.make(), self.batches("test"), "test")
        with self.assertRaisesRegex(ValueError, "expected 'train'"):
            evaluate_split(self.make(), self.batches("val"), "train")

    def test_duplicate_or_missing_doc_segments(self):
        batches = self.batches()
        with self.assertRaisesRegex(ValueError, "repeated"):
            evaluate_split(self.make(), (*batches, batches[0]), "val")
        with self.assertRaises(ValueError):
            evaluate_split(self.make(), batches[1:], "val")

    def test_missing_document_and_invalid_language(self):
        batches = self.batches()
        for langs in ({"a": "ar"}, {"a": "ar", "b": "en", "c":"other"},
                      {"a": "arabic", "b": "en"}):
            with self.assertRaises(ValueError):
                evaluate_split(self.make(), batches, "val", doc_languages=langs)

    def test_nonfinite_logits_restore_modes(self):
        model = self.make()
        model.train()
        batch = self.batches()[0]
        logits = torch.full((*batch.labels.shape, 768), float("nan"), dtype=torch.float64)
        with mock.patch.object(model, "forward_batch", return_value=logits):
            with self.assertRaises(FloatingPointError):
                evaluate_split(model, [batch], "val")
        self.assertTrue(model.training)

    def test_bpb_content_only_utf8_with_exact_manual_nll(self):
        texts = {"a": "\u0639\u0631\u0628\u064a", "b": "English"}
        batches = self.batches(texts=texts, chunk=2)
        model = self.make()
        observed = evaluate_split(model, batches, "val", doc_texts=texts,
                                  tokenizer=self.tokenizer)
        terms = []
        with torch.no_grad():
            for batch in batches:
                logits = model.forward_batch(batch)
                losses = cross_entropy(logits.reshape(-1, 768), batch.labels.reshape(-1),
                                       reduction="none")
                y = batch.labels.reshape(-1)
                terms.extend(losses[(y != self.tokenizer.EOS_ID) & (y >= 0)].tolist())
        total_bytes = sum(len(x.encode("utf-8")) for x in texts.values())
        self.assertEqual(observed.content_bpb.utf8_bytes, total_bytes)
        self.assertEqual(observed.content_bpb.content_target_count, observed.target_count - 2)
        self.assertAlmostEqual(observed.content_bpb.sum_nll, math.fsum(terms), places=10)
        self.assertAlmostEqual(observed.content_bpb.bits_per_byte,
                               math.fsum(terms) / total_bytes / math.log(2), places=10)
        self.assertIn("bits_per_byte", asdict(observed)["content_bpb"])

    def test_bpb_rejects_wrong_text_and_tokenizer(self):
        texts = {"a": "\u0639\u0631\u0628\u064a", "b": "English"}
        batches = self.batches(texts=texts)
        model = self.make()
        with self.assertRaisesRegex(ValueError, "conserve"):
            evaluate_split(model, batches, "val", doc_texts={"a": "\u0639\u0631\u0628\u064a\u0629", "b":"English"},
                           tokenizer=self.tokenizer)
        with self.assertRaisesRegex(ValueError, "matching tokenizer"):
            evaluate_split(model, batches, "val", doc_texts=texts)
        with self.assertRaisesRegex(ValueError, "without doc_texts"):
            evaluate_split(model, batches, "val", tokenizer=self.tokenizer)

    def test_content_bpb_invalid_counts(self):
        with self.assertRaises(ValueError):
            ContentBPB(2, 0, 1.)
        with self.assertRaises(ValueError):
            ContentBPB(2, 2, -1.)
