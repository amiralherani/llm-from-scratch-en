"""CH25: an independent check of the NLL, the ownership of the targets, accumulation and numeric rejection."""
from dataclasses import replace
import math
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_batch import chat_forward, collate_chat_encodings
from arabic_llm.chat_template import Message, encode_chat
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.sft import SFTTrainer, evaluate_sft, make_sft_labels, sft_nll
from arabic_llm.tensor_batch import IGNORE_INDEX, load_frozen_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class SFTTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_frozen_tokenizer()
        cls.config = load_model_config(
            ROOT / "configs/model/tiny_frozen.json",
            tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json",
        )
        cls.short = encode_chat(cls.tok, (
            Message("user", "1+1?"), Message("assistant", "2."),
        ), max_tokens=128)
        cls.long = encode_chat(cls.tok, (
            Message("system", "\u0643\u0646 \u0648\u0627\u0636\u062d\u064b\u0627."),
            Message("user", "Sum 1+2."),
            Message("assistant", "The answer is 3."),
            Message("user", "[assistant]\n4+2?"),
            Message("assistant", "\u0633\u062a\u0629\u061b \u0627\u0644\u0646\u0627\u062a\u062c \u0647\u0648 6."),
        ), max_tokens=128)

    def batch(self, *encodings):
        return collate_chat_encodings(encodings, vocab_size=self.tok.vocab_size,
                                       max_context=128, tokenizer=self.tok)

    def model(self):
        return PackedDecoderLM(self.config, seed=202625)

    def trainer(self, model, steps=2, max_norm=None):
        optimizer = ReferenceAdamW(model.parameters(), lr=0.012, eps=1e-5)
        schedule = WarmupCosineSchedule(4, 2, 0.001, 0.0002)
        return SFTTrainer(model, optimizer, schedule, accumulation_steps=steps,
                          max_grad_norm=max_norm)

    @staticmethod
    def independent_positions(batch):
        # we go back to the answers' limits in the source sequence before the shift, not to candidate_mask.
        return [(row, i - 1, enc.ids[i])
                for row, enc in enumerate(batch.encodings)
                for span in enc.spans
                if span.role == "assistant" and span.kind in ("content", "eos")
                for i in range(span.start, span.end)]

    def test_labels_and_first_token_eos(self):
        batch = self.batch(self.short, self.long)
        before = {name: value.clone() for name, value in vars(batch).items()
                  if isinstance(value, torch.Tensor)}
        labels = make_sft_labels(batch)
        expected = torch.full_like(batch.target_ids, IGNORE_INDEX)
        for row, col, token in self.independent_positions(batch):
            expected[row, col] = token
        self.assertTrue(torch.equal(labels, expected))
        for row, enc in enumerate(batch.encodings):
            for span in enc.spans:
                if span.role == "assistant" and span.kind in ("content", "eos"):
                    self.assertEqual(labels[row, span.start - 1].item(), enc.ids[span.start])
                elif span.kind in ("content", "eos", "header"):
                    self.assertTrue((labels[row, span.start - 1:span.end - 1] == IGNORE_INDEX).all())
        self.assertTrue((labels[~batch.valid_mask] == IGNORE_INDEX).all())
        labels.fill_(12)
        for name, value in before.items():
            self.assertTrue(torch.equal(getattr(batch, name), value))

    def test_manual_logsumexp_and_zero_direct_gradient(self):
        batch = self.batch(self.short, self.long)
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn((*batch.target_ids.shape, batch.vocab_size), generator=gen,
                             dtype=torch.float64, requires_grad=True)
        positions = self.independent_positions(batch)
        # the manual reference formula: log Σ_j exp(z_j) − z_y.
        manual = torch.stack([torch.logsumexp(logits[r, c], 0) - logits[r, c, tok]
                              for r, c, tok in positions]).sum()
        total, count, mean = sft_nll(logits, batch)
        self.assertEqual(count, len(positions))
        torch.testing.assert_close(total, manual, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(mean, manual / len(positions), rtol=1e-12, atol=1e-12)
        mean.backward()
        self.assertEqual(float(logits.grad[~batch.assistant_candidate_mask].abs().max()), 0.0)
        for r, c, tok in positions:
            grad = logits[r, c].detach().softmax(dim=0)
            grad[tok] -= 1
            torch.testing.assert_close(logits.grad[r, c], grad / count, rtol=1e-12, atol=1e-12)

    def test_reject_bad_shapes_dtype_and_nonfinite_even_masked(self):
        batch = self.batch(self.short)
        logits = torch.zeros((*batch.target_ids.shape, batch.vocab_size))
        for bad in (logits[..., :-1], logits[:, :-1], logits[0]):
            with self.assertRaises(ValueError):
                sft_nll(bad, batch)
        for bad in (logits.long(), logits.half()):
            with self.assertRaises(TypeError):
                sft_nll(bad, batch)
        for scalar in (float("inf"), -float("inf"), float("nan")):
            bad = logits.clone()
            bad[0, 0, 0] = scalar  # the role header's position is left out of the loss.
            self.assertFalse(batch.assistant_candidate_mask[0, 0])
            with self.assertRaises(FloatingPointError):
                sft_nll(bad, batch)
        bad_batch = replace(batch, assistant_candidate_mask=~batch.assistant_candidate_mask)
        with self.assertRaises(ValueError):
            make_sft_labels(bad_batch)

    def test_weighted_evaluation_and_exact_mode_restoration(self):
        model = self.model()
        model.train(True)
        next(iter(model.children())).eval()  # a sub-state that differs on purpose.
        modes = tuple(m.training for m in model.modules())
        before = tuple(p.detach().clone() for p in model.parameters())
        a, b = self.batch(self.short), self.batch(self.long, self.short)
        seen = []
        def inspect_mode(module, args):
            seen.append((torch.is_grad_enabled(), tuple(m.training for m in model.modules())))
        with model.register_forward_pre_hook(inspect_mode):
            result = evaluate_sft(model, (a, b))
        self.assertEqual(tuple(m.training for m in model.modules()), modes)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(not grad and not any(flags) for grad, flags in seen))
        self.assertEqual(result.target_count, a.assistant_candidate_count + b.assistant_candidate_count)
        self.assertEqual(result.valid_target_count, a.target_count + b.target_count)
        self.assertEqual(result.examples, 3)
        self.assertEqual(result.batches, 2)
        model.eval()
        with torch.no_grad():
            summed_a, count_a, _ = sft_nll(chat_forward(model, a), a)
            summed_b, count_b, _ = sft_nll(chat_forward(model, b), b)
        manual_mean = (summed_a.item() + summed_b.item()) / (count_a + count_b)
        self.assertAlmostEqual(result.mean_nll, manual_mean, places=7)
        self.assertAlmostEqual(result.ppl, math.exp(manual_mean), places=7)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for p, old in zip(model.parameters(), before):
            self.assertTrue(torch.equal(p, old))
        with self.assertRaises(ValueError):
            evaluate_sft(model, ())

    def test_unequal_accumulation_grad_and_weight_parity(self):
        m1, m2 = self.model(), self.model()
        a, b = self.batch(self.short), self.batch(self.long, self.short)
        full = self.batch(self.short, self.long, self.short)
        self.assertNotEqual(a.assistant_candidate_count, b.assistant_candidate_count)
        t1, t2 = self.trainer(m1), self.trainer(m2, steps=1)
        w1, w2 = t1.train_window((a, b)), t2.train_window((full,))
        self.assertFalse(w1.skipped or w2.skipped)
        self.assertEqual(w1.target_count, w2.target_count)
        self.assertAlmostEqual(w1.mean_nll, w2.mean_nll, places=5)
        for p, q in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=3e-4, atol=1e-6)
            torch.testing.assert_close(p, q, rtol=3e-5, atol=1e-6)

    def test_gradient_clip_and_true_tail_count(self):
        model = self.model()
        trainer = self.trainer(model, max_norm=0.025)
        a, b = self.batch(self.short), self.batch(self.long)
        result = trainer.train_epoch((a, b, a))
        self.assertEqual(result.successful_updates, 2)
        self.assertEqual(result.attempted_windows, 2)
        self.assertEqual(result.skipped_target_count, 0)
        self.assertEqual([w.micro_batches for w in result.windows], [2, 1])
        self.assertEqual(result.target_count, 2 * a.assistant_candidate_count + b.assistant_candidate_count)
        self.assertEqual([w.lr for w in result.windows], [0.0005, 0.001])
        for w in result.windows:
            self.assertGreater(w.grad_norm, 0.025)
            self.assertLessEqual(w.clipped_grad_norm, 0.02500002)

    def test_skip_bad_grad_no_lr_or_state_advance(self):
        model = self.model()
        trainer = self.trainer(model)
        a, b = self.batch(self.short), self.batch(self.long)
        before = tuple(p.detach().clone() for p in model.parameters())
        lr0 = trainer.optimizer.param_groups[0]["lr"]
        param = next(model.parameters())
        with param.register_hook(lambda g: torch.full_like(g, float("nan"))):
            bad = trainer.train_window((a, b))
        self.assertTrue(bad.skipped)
        self.assertIsNone(bad.update)
        self.assertIn("gradient", bad.skip_reason)
        self.assertEqual(trainer.completed_updates, 0)
        self.assertEqual(trainer.attempted_windows, 1)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], lr0)
        self.assertFalse(trainer.optimizer.state)
        for p, old in zip(model.parameters(), before):
            self.assertTrue(torch.equal(p, old))
            self.assertIsNone(p.grad)
        good = trainer.train_window((a, b))
        self.assertFalse(good.skipped)
        self.assertEqual(good.update, 1)
        self.assertEqual(good.lr, bad.lr)
        self.assertEqual(trainer.attempted_windows, 2)
        self.assertEqual(trainer.completed_updates, 1)

    def test_numeric_forward_skip_and_malformed_preflight_no_attempt(self):
        model = self.model()
        trainer = self.trainer(model)
        a, b = self.batch(self.short), self.batch(self.long)
        before = tuple(p.detach().clone() for p in model.parameters())
        bad = replace(b, target_ids=b.target_ids + 1)
        with self.assertRaises(ValueError):
            trainer.train_window((a, bad))
        self.assertEqual(trainer.attempted_windows, 0)
        with patch("arabic_llm.sft.chat_forward", side_effect=(
            chat_forward(model, a), torch.full((*b.target_ids.shape, b.vocab_size), float("nan"))
        )):
            row = trainer.train_window((a, b))
        self.assertTrue(row.skipped)
        self.assertEqual(row.processed_micro_batches, 1)
        self.assertIsNone(row.sum_nll)
        self.assertEqual(trainer.completed_updates, 0)
        self.assertEqual(trainer.attempted_windows, 1)
        for p, old in zip(model.parameters(), before):
            self.assertTrue(torch.equal(p, old))
            self.assertIsNone(p.grad)
        # a NaN evaluation raises the exception, and restores the model's state in finally.
        model.train()
        with patch("arabic_llm.sft.chat_forward", return_value=torch.full(
            (*a.target_ids.shape, a.vocab_size), float("nan")
        )):
            with self.assertRaises(FloatingPointError):
                evaluate_sft(model, (a,))
        self.assertTrue(model.training)

    def test_fresh_optimizer_required_and_initial_nan_fails_closed(self):
        model = self.model()
        trainer = self.trainer(model)
        self.assertFalse(trainer.train_window((self.batch(self.short),)).skipped)
        with self.assertRaisesRegex(ValueError, "fresh optimizer"):
            SFTTrainer(model, trainer.optimizer, trainer.schedule)
        trainer2 = self.trainer(model)
        with torch.no_grad():
            next(model.parameters()).reshape(-1)[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            trainer2.train_window((self.batch(self.short),))
        self.assertEqual(trainer2.attempted_windows, 0)
        with self.assertRaises(FloatingPointError):
            evaluate_sft(model, (self.batch(self.short),))
