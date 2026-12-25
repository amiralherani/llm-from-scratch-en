"""CH23: synthetic tests only; they do not open the frozen test set."""
from dataclasses import asdict, replace
import math
from pathlib import Path
from unittest import TestCase, mock

import torch
from torch.utils.data import DataLoader

from arabic_llm.heldout_evaluation import evaluate_heldout, HeldoutEvaluationMetrics
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import (
    PackedDataset, chunk_content_ids, collate_packed_rows, pack_segments,
)
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.training_diagnostics import evaluate_split
from arabic_llm.tokenizer import ByteBPETokenizer


ROOT = Path(__file__).resolve().parents[1]
TEXTS = {"one": "\u0623\u0647\u0644\u0627\u064b \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "two": "a tokenized sentence."}
LANGUAGES = {"one": "ar", "two": "en"}


class HeldoutTests(TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "artifacts/tokenizer_ch02.json"
        cls.tok = ByteBPETokenizer.load(path)
        cls.cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                    tokenizer_path=path)

    def make(self):
        return PackedDecoderLM(self.cfg, seed=123, dtype=torch.float64)

    def rows(self, split="test", *, texts=None, chunk=3, pack=False):
        texts = TEXTS if texts is None else texts
        segments = tuple(s for doc_id, text in texts.items() for s in chunk_content_ids(
            doc_id, self.tok.encode(text), vocab_size=768, chunk_length=chunk, split=split))
        return pack_segments(segments, context_length=128, pack=pack)

    def batch(self, rows):
        return collate_packed_rows(rows, vocab_size=768, max_context=128)

    def batches(self, split="test", **kw):
        rows = self.rows(split, **kw)
        # at least two groups, with padding or different sizes.
        return tuple(self.batch(rows[i:i + 2]) for i in range(0, len(rows), 2))

    def evaluate(self, model, batches, **overrides):
        args = {"doc_languages": LANGUAGES, "doc_texts": TEXTS, "tokenizer": self.tok}
        return evaluate_heldout(model, batches, **(args | overrides))

    def test_manual_scalar_oracle_nll_bpb_counts(self):
        model = self.make()
        batches = self.batches()
        result = self.evaluate(model, batches)
        by_doc = {"one": [], "two": []}
        content = []
        with torch.no_grad():
            for batch in batches:
                logits = model.forward_batch(batch)
                for i, row in enumerate(batch.rows):
                    offset = 0
                    for seg in row.segments:
                        for k, token in enumerate(seg.labels):
                            z = logits[i, offset + k].tolist()
                            peak = max(z)
                            # an independent oracle: logsumexp in Python, not cross_entropy.
                            value = peak + math.log(math.fsum(
                                math.exp(v - peak) for v in z)) - z[token]
                            by_doc[seg.doc_id].append(value)
                            if token != self.tok.EOS_ID:
                                content.append(value)
                        offset += seg.length
        expected = {doc: len(self.tok.encode(text)) + 1 for doc, text in TEXTS.items()}
        total = math.fsum(v for values in by_doc.values() for v in values)
        n = sum(expected.values())
        self.assertEqual(result.split, "test")
        self.assertEqual(result.target_count, n)
        self.assertEqual(result.batches, len(batches))
        self.assertAlmostEqual(result.sum_nll, total, places=10)
        self.assertAlmostEqual(result.mean_nll, total / n, places=10)
        self.assertAlmostEqual(result.perplexity, math.exp(total / n), places=9)
        for doc, lang in LANGUAGES.items():
            metric = result.by_language[lang]
            self.assertEqual(metric.target_count, expected[doc])
            self.assertAlmostEqual(metric.sum_nll, math.fsum(by_doc[doc]), places=10)
        b = result.content_bpb
        self.assertEqual(b.content_target_count, n - len(TEXTS))
        self.assertEqual(b.utf8_bytes, sum(len(t.encode("utf-8")) for t in TEXTS.values()))
        self.assertAlmostEqual(b.sum_nll, math.fsum(content), places=10)
        self.assertAlmostEqual(b.bits_per_byte, math.fsum(content) / b.utf8_bytes / math.log(2),
                               places=10)
        self.assertEqual(asdict(result)["content_bpb"]["bits_per_byte"], b.bits_per_byte)

    def test_matches_ch22_synthetic_val_but_distinct_split_fingerprint(self):
        model = self.make()
        a = self.evaluate(model, self.batches())
        b = evaluate_split(model, self.batches("val"), "val", doc_texts=TEXTS,
                           doc_languages=LANGUAGES, tokenizer=self.tok)
        self.assertEqual(a.target_count, b.target_count)
        self.assertAlmostEqual(a.sum_nll, b.sum_nll, places=10)
        self.assertAlmostEqual(a.content_bpb.bits_per_byte, b.content_bpb.bits_per_byte,
                               places=10)
        self.assertNotEqual(a.fingerprint, b.fingerprint)
        with self.assertRaisesRegex(ValueError, "not test"):
            evaluate_split(model, self.batches(), "test", doc_languages=LANGUAGES,
                           doc_texts=TEXTS, tokenizer=self.tok)

    def test_repacking_and_order_invariant(self):
        model = self.make()
        a = self.evaluate(model, self.batches())
        b = self.evaluate(model, [self.batch(tuple(reversed(self.rows(pack=True))))])
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.target_count, b.target_count)
        self.assertAlmostEqual(a.sum_nll, b.sum_nll, places=10)
        self.assertNotEqual(a.batches, b.batches)

    def test_mixed_modes_and_existing_grads_are_preserved(self):
        model = self.make()
        model.train()
        model.blocks[0].eval()
        modes = [m.training for m in model.modules()]
        params = tuple(model.parameters())
        snapshots = tuple(p.detach().clone() for p in params)
        for p in params:
            p.grad = torch.ones_like(p)
        grad_snapshots = tuple(p.grad.clone() for p in params)
        op = model.forward_batch

        def watched(batch):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(any(m.training for m in model.modules()))
            return op(batch)

        with mock.patch.object(model, "forward_batch", side_effect=watched):
            self.evaluate(model, self.batches())
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(params, snapshots)))
        self.assertTrue(all(torch.equal(p.grad, q) for p, q in zip(params, grad_snapshots)))

    def test_fully_frozen_model_is_supported(self):
        model = self.make().requires_grad_(False)
        result = self.evaluate(model, self.batches())
        self.assertGreater(result.target_count, 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))

    def test_wrong_split_rejected_before_any_forward(self):
        model = self.make()
        good = self.batches()
        for bad in (self.batches("train"), self.batches("val"), self.batches(None),
                    iter((*good, self.batches("train")[0]))):
            with self.subTest(bad=type(bad)), mock.patch.object(model, "forward_batch") as f:
                with self.assertRaisesRegex(ValueError, "expected 'test'"):
                    self.evaluate(model, bad)
                f.assert_not_called()

    def test_duplicate_and_missing_segments_before_forward(self):
        model = self.make()
        batches = self.batches()
        for data in ((*batches, batches[0]), batches[1:], batches[:-1], ()):
            with self.subTest(size=len(data)), mock.patch.object(model, "forward_batch") as f:
                with self.assertRaises(ValueError):
                    self.evaluate(model, data)
                f.assert_not_called()

    def test_missing_whole_doc_and_foreign_id_before_forward(self):
        one = self.batches(texts={"one": TEXTS["one"]})
        foreign = self.batches(texts={"bad": "other", **TEXTS})
        model = self.make()
        for batches in (one, foreign):
            with mock.patch.object(model, "forward_batch") as f:
                with self.assertRaises(ValueError):
                    self.evaluate(model, batches)
                f.assert_not_called()

    def test_mutated_label_rejected_before_forward(self):
        model = self.make()
        batches = self.batches()
        bad_labels = batches[0].labels.clone()
        bad_labels[0, 0] = (int(bad_labels[0, 0]) + 1) % 768
        corrupted = (replace(batches[0], labels=bad_labels), *batches[1:])
        with mock.patch.object(model, "forward_batch") as f:
            with self.assertRaisesRegex(ValueError, "labels contradict"):
                self.evaluate(model, corrupted)
            f.assert_not_called()

    def test_wrong_text_and_invalid_metadata(self):
        model = self.make()
        batches = self.batches()
        variants = (
            {"doc_texts": {"one": "\u063a\u064a\u0631 \u0645\u0637\u0627\u0628\u0642", "two": TEXTS["two"]}},
            {"doc_languages": {"one": "ar", "two": "english"}},
            {"doc_languages": {"one": "ar"}},
            {"doc_texts": {}},
            {"doc_texts": {"one": "", "two": TEXTS["two"]}},
        )
        for args in variants:
            with self.subTest(args=args), mock.patch.object(model, "forward_batch") as f:
                with self.assertRaises(ValueError):
                    self.evaluate(model, batches, **args)
                f.assert_not_called()

    def test_wrong_tokenizer_same_vocabulary_rejected(self):
        bad = ByteBPETokenizer()
        for i in range(768 - bad.BASE_VOCAB_SIZE):
            bad._append_merge((i // 256, i % 256))
        self.assertEqual(bad.vocab_size, self.tok.vocab_size)
        model = self.make()
        with mock.patch.object(model, "forward_batch") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.evaluate(model, self.batches(), tokenizer=bad)
            run.assert_not_called()

    def test_new_evaluator_dataloader_omitted_rows(self):
        rows = self.rows()
        dataset = PackedDataset(rows, 768, 128, "test", 3)
        loader = DataLoader(dataset, batch_size=2, sampler=list(range(len(rows) - 1)),
                            collate_fn=self.batch)
        model = self.make()
        with mock.patch.object(model, "forward_batch") as run:
            with self.assertRaisesRegex(RuntimeError, "omitted dataset rows"):
                self.evaluate(model, loader)
            run.assert_not_called()

    def test_declared_length_disagreement(self):
        class Inconsistent:
            def __init__(self, values):
                self.values = values
            def __len__(self):
                return len(self.values) + 1
            def __iter__(self):
                return iter(self.values)
        model = self.make()
        with mock.patch.object(model, "forward_batch") as run:
            with self.assertRaisesRegex(RuntimeError, "disagrees with len"):
                self.evaluate(model, Inconsistent(self.batches()))
            run.assert_not_called()

    def test_bad_logits_fail_and_restore_modes(self):
        model = self.make()
        model.train()
        model.blocks[0].eval()
        modes = [m.training for m in model.modules()]
        batches = self.batches()
        shape = (*batches[0].labels.shape, 768)
        nan = torch.full(shape, float("nan"), dtype=torch.float64)
        with mock.patch.object(model, "forward_batch", return_value=nan):
            with self.assertRaisesRegex(FloatingPointError, "nonfinite"):
                self.evaluate(model, batches)
        self.assertEqual(modes, [m.training for m in model.modules()])
        with mock.patch.object(model, "forward_batch", return_value=torch.zeros((1, 1, 1))):
            with self.assertRaisesRegex(ValueError, "logits"):
                self.evaluate(model, batches)
        self.assertEqual(modes, [m.training for m in model.modules()])

    def test_metric_constructor_rejects_non_test_and_broken_breakdown(self):
        good = self.evaluate(self.make(), self.batches())
        self.assertIsInstance(good, HeldoutEvaluationMetrics)
        for update in ({"split": "val"}, {"by_language": {}}, {"fingerprint": "invalid"},
                       {"target_count": good.target_count + 1},
                       {"sum_nll": good.sum_nll + 1}):
            with self.assertRaises(ValueError):
                replace(good, **update)
