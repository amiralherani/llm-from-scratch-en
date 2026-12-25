"""CH26 — oracles independently derived from definition and assistant spans."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
import math

import torch

from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_template import Message
from arabic_llm.dpo import DPOTrainer, dpo_terms, evaluate_dpo, sequence_logprobs
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.preference_data import PreferenceRecord, collate_preference_records
from arabic_llm.tensor_batch import load_frozen_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class DPOTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_frozen_tokenizer()
        cls.config = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                       tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
        # test examples independent of the training corpus (covering equal and unequal lengths).
        examples = [
            ("en", (Message("user", "3+1?"),), "4", "5"),
            ("en", (Message("system", "Reply plainly."), Message("user", "Name an even number.")), "2", "Three is an odd number."),
            ("ar", (Message("user", "\u0645\u0627 \u0639\u0643\u0633 \u0637\u0648\u064a\u0644\u061f"),), "short", "\u0623\u0637\u0648\u0644 \u0643\u062b\u064a\u0631\u064b\u0627"),
        ]
        cls.records = tuple(PreferenceRecord(f"case-{i}", f"group-{i}", language, prompt,
                                             chosen, rejected, "test fixture", "original")
                            for i, (language,prompt,chosen,rejected) in enumerate(examples))

    def batch(self, start=0, count=3):
        return collate_preference_records(self.records[start:start+count], self.tok,
                                          max_context=128)

    def model(self, seed=202626):
        return PackedDecoderLM(self.config, seed=seed)

    def reference(self, seed=202626):
        return self.model(seed).requires_grad_(False).eval()

    def trainer(self, model, reference, steps=2, max_norm=None):
        optimizer = ReferenceAdamW(model.parameters(), lr=0.012, eps=1e-5)
        schedule = WarmupCosineSchedule(4, 2, 0.001, 0.0002)
        return DPOTrainer(model, reference, optimizer, schedule, beta=0.2,
                          accumulation_steps=steps, max_grad_norm=max_norm)

    @staticmethod
    def positions(batch, row):
        enc = batch.encodings[row]
        return [(i - 1, enc.ids[i]) for span in enc.spans
                if span.role == "assistant" and span.kind in ("content", "eos")
                for i in range(span.start, span.end)]

    @classmethod
    def manual_logps(cls, logits, batch):
        return torch.stack([
            torch.stack([logits[row,c,t] - torch.logsumexp(logits[row,c], dim=0)
                         for c,t in cls.positions(batch, row)]).sum()
            for row in range(len(batch.encodings))
        ])

    def test_fp64_independent_logsumexp_and_mask_gradients(self):
        pair = self.batch()
        gen = torch.Generator().manual_seed(64)
        for branch in (pair.chosen, pair.rejected):
            logits = torch.randn((*branch.target_ids.shape, branch.vocab_size),
                                 generator=gen, dtype=torch.float64, requires_grad=True)
            actual = sequence_logprobs(logits, branch)
            manual = self.manual_logps(logits, branch)
            torch.testing.assert_close(actual, manual, rtol=1e-12, atol=1e-12)
            actual.sum().backward()
            self.assertEqual(logits.grad[~branch.assistant_candidate_mask].abs().max().item(), 0)
            for row in range(len(branch.encodings)):
                positions = self.positions(branch, row)
                self.assertGreater(len(positions), 1)
                self.assertEqual(positions[-1][1], self.tok.EOS_ID)
                for c, token in positions:
                    oracle = -logits[row,c].detach().softmax(dim=-1)
                    oracle[token] += 1
                    torch.testing.assert_close(logits.grad[row,c], oracle, rtol=1e-12, atol=1e-12)

    def test_sequence_sum_not_length_normalized(self):
        # Uniform distribution: -N log V. Test both equal and unequal response lengths.
        pair = self.batch(0, len(self.records))
        counts = []
        for branch in (pair.chosen, pair.rejected):
            logits = torch.zeros((*branch.target_ids.shape, branch.vocab_size),
                                 dtype=torch.float64)
            count = [len(self.positions(branch, row)) for row in range(branch.input_ids.shape[0])]
            counts.append(count)
            expected = -torch.tensor(count, dtype=torch.float64) * math.log(branch.vocab_size)
            torch.testing.assert_close(sequence_logprobs(logits, branch), expected,
                                       rtol=1e-12, atol=1e-12)
        self.assertTrue(any(a == b for a,b in zip(*counts)), "need equal answer length examples")
        self.assertTrue(any(a != b for a,b in zip(*counts)), "need unequal answer length examples")
        self.assertTrue(any(any((~branch.valid_mask).flatten().tolist())
                            for branch in (pair.chosen, pair.rejected)), "need padded branch")

    def test_dpo_definition_gradient_and_reference_detach(self):
        beta = 0.2
        pc = torch.tensor([-3., -6., -4.], dtype=torch.float64, requires_grad=True)
        pr = torch.tensor([-7., -2., -3.], dtype=torch.float64, requires_grad=True)
        rc = torch.tensor([-8., -5., -4.], dtype=torch.float64, requires_grad=True)
        rr = torch.tensor([-8., -3., -3.], dtype=torch.float64, requires_grad=True)
        terms = dpo_terms(pc, pr, rc, rr, beta=beta)
        margins = [beta*((p-q)-(r-s)) for p,q,r,s in
                   zip(pc.tolist(), pr.tolist(), rc.tolist(), rr.tolist())]
        losses = [math.log1p(math.exp(-m)) for m in margins]
        torch.testing.assert_close(terms.losses, torch.tensor(losses, dtype=torch.float64),
                                   rtol=1e-12, atol=1e-12)
        terms.losses.sum().backward()
        expected = torch.tensor([-beta/(1+math.exp(m)) for m in margins], dtype=torch.float64)
        torch.testing.assert_close(pc.grad, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(pr.grad, -expected, rtol=1e-12, atol=1e-12)
        self.assertIsNone(rc.grad)
        self.assertIsNone(rr.grad)
        self.assertTrue((pc.grad < 0).all() and (pr.grad > 0).all())

    def test_stable_extreme_margin_and_invalid_beta(self):
        pc = torch.tensor([-20000., -1.], dtype=torch.float64)
        pr = torch.tensor([-1., -20000.], dtype=torch.float64)
        rc = rr = torch.tensor([-10., -10.], dtype=torch.float64)
        terms = dpo_terms(pc, pr, rc, rr, beta=1)
        self.assertAlmostEqual(terms.losses[0].item(), 19999.)
        self.assertAlmostEqual(terms.losses[1].item(), 0.)
        for beta in (False, "0.2", 0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                dpo_terms(pc, pr, rc, rr, beta=beta)
        with self.assertRaises(ValueError):
            dpo_terms(pc.reshape(2, 1), pr, rc, rr, beta=1.)
        with self.assertRaises(ValueError):
            dpo_terms(pc, pr[:1], rc, rr, beta=1.)
        with self.assertRaises(FloatingPointError):
            dpo_terms(pc, pr, rc * float("inf"), rr, beta=1.)

    def test_noncanonical_logits_rejected_including_masked_positions(self):
        batch = self.batch(0, 1).chosen
        logits = torch.zeros((*batch.target_ids.shape, batch.vocab_size))
        with self.assertRaises(ValueError):
            sequence_logprobs(logits[..., :-1], batch)
        with self.assertRaises(TypeError):
            sequence_logprobs(logits.half(), batch)
        self.assertFalse(batch.assistant_candidate_mask[0,0].item())
        for value in (float("nan"), float("inf"), float("-inf")):
            corrupted = logits.clone()
            corrupted[0,0,0] = value
            with self.assertRaises(FloatingPointError):
                sequence_logprobs(corrupted, batch)
        with self.assertRaises(ValueError):
            sequence_logprobs(logits, replace(batch, assistant_candidate_mask=~batch.assistant_candidate_mask))

    def test_initial_log2_ties_reference_frozen_and_evaluation_restores_mode(self):
        policy, ref = self.model(), self.reference()
        policy.train(True)
        next(iter(policy.children())).eval()
        modes = tuple(m.training for m in policy.modules())
        initial = tuple(p.detach().clone() for p in ref.parameters())
        calls = []
        def check_forward(module, inputs):
            calls.append((torch.is_grad_enabled(), any(m.training for m in module.modules())))
        with ref.register_forward_pre_hook(check_forward):
            metrics = evaluate_dpo(policy, ref, (self.batch(0, 1), self.batch(1,2)), beta=0.2)
        self.assertEqual(metrics.pair_count, 3)
        self.assertEqual(metrics.batches, 2)
        self.assertAlmostEqual(metrics.mean_loss, math.log(2.), places=7)
        self.assertEqual(metrics.tie_count, 3)
        self.assertEqual(metrics.chosen_win_count, 0)
        self.assertEqual(metrics.mean_margin, 0.)
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(not grad and not mode for grad,mode in calls))
        self.assertEqual(tuple(m.training for m in policy.modules()), modes)
        self.assertTrue(all(p.grad is None and torch.equal(p, old)
                            for p,old in zip(ref.parameters(), initial)))
        with self.assertRaises(ValueError):
            evaluate_dpo(policy, ref, (), beta=0.2)

    def test_manual_full_forward_oracle_on_distinct_weights(self):
        policy, ref = self.model(202627).eval(), self.reference()
        batches = (self.batch(0, 1), self.batch(1, 2))
        margins, losses, gp, gr = [], [], [], []
        with torch.no_grad():
            for pair in batches:
                arrays = []
                for model in (policy, ref):
                    for cb in (pair.chosen, pair.rejected):
                        # an independent path: direct-forward, then FP64 logsumexp from the original limits.
                        logits = model(cb.input_ids, segment_ids=cb.segment_ids,
                                       position_ids=cb.position_ids, valid_mask=cb.valid_mask)
                        arrays.append(self.manual_logps(logits.double(), cb).tolist())
                for pc,pr,rc,rr in zip(*arrays):
                    gp.append(pc-pr)
                    gr.append(rc-rr)
                    m = 0.2 * (gp[-1] - gr[-1])
                    margins.append(m)
                    losses.append(math.log1p(math.exp(-m)))
        m = evaluate_dpo(policy, ref, batches, beta=0.2)
        self.assertEqual(m.pair_count, 3)
        self.assertAlmostEqual(m.mean_loss, math.fsum(losses)/3., delta=2e-6)
        self.assertAlmostEqual(m.mean_margin, math.fsum(margins)/3., delta=2e-6)
        self.assertAlmostEqual(m.mean_policy_gap, math.fsum(gp)/3., delta=8e-6)
        self.assertAlmostEqual(m.mean_reference_gap, math.fsum(gr)/3., delta=8e-6)
        self.assertEqual(m.accuracy, sum(1 if x>0 else 0.5 if x==0 else 0 for x in margins)/3.)

    def test_reference_alias_and_unfrozen_mode_rejected(self):
        policy, ref = self.model(), self.reference()
        with self.assertRaises(ValueError):
            evaluate_dpo(policy, policy, (self.batch(0,1),), beta=0.2)
        ref.train()
        with self.assertRaises(ValueError):
            self.trainer(policy, ref)
        ref.eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            self.trainer(policy, ref)
        ref.requires_grad_(False)
        # a different Parameter with a new identity that shares storage with the training policy.
        ref.token_embedding.weight = torch.nn.Parameter(policy.token_embedding.weight.detach(),
                                                         requires_grad=False)
        with self.assertRaises(ValueError):
            self.trainer(policy, ref)
        ref = self.reference()
        optimizer = ReferenceAdamW((*policy.parameters(), *ref.parameters()), lr=0.001)
        with self.assertRaises(ValueError):
            DPOTrainer(policy, ref, optimizer, WarmupCosineSchedule(4, 2, 0.001, 0.0002),
                       beta=0.2)

    def test_pair_weighted_accumulation_and_real_weight_parity(self):
        policy1, policy2 = self.model(), self.model()
        ref1, ref2 = self.reference(), self.reference()
        r0 = [p.detach().clone() for p in ref1.parameters()]
        t1, t2 = self.trainer(policy1, ref1), self.trainer(policy2, ref2, steps=1)
        w1 = t1.train_window((self.batch(0,1), self.batch(1,2)))
        w2 = t2.train_window((self.batch(0,3),))
        self.assertFalse(w1.skipped or w2.skipped)
        self.assertEqual(w1.pair_count, 3)
        self.assertEqual(w2.pair_count, 3)
        self.assertEqual(t1.completed_updates, 1)
        self.assertEqual(t1.attempted_windows, 1)
        self.assertAlmostEqual(w1.mean_loss, w2.mean_loss, places=6)
        for p,q in zip(policy1.parameters(), policy2.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=3e-4, atol=2e-6)
            torch.testing.assert_close(p, q, rtol=3e-5, atol=2e-6)
        self.assertTrue(all(p.grad is None and torch.equal(p, old)
                            for p,old in zip(ref1.parameters(), r0)))

    def test_clip_tail_skip_and_success_clock(self):
        policy, ref = self.model(), self.reference()
        trainer = self.trainer(policy, ref, max_norm=0.04)
        p0 = [p.detach().clone() for p in policy.parameters()]
        r0 = [p.detach().clone() for p in ref.parameters()]
        lr0 = trainer.optimizer.param_groups[0]["lr"]
        with next(policy.parameters()).register_hook(lambda g: torch.full_like(g,float("nan"))):
            fail = trainer.train_window((self.batch(0,1), self.batch(1,2)))
        self.assertTrue(fail.skipped)
        self.assertIsNone(fail.update)
        self.assertEqual(fail.processed_micro_batches, 2)
        self.assertEqual(fail.pair_count, 3)
        self.assertIn("gradient", fail.skip_reason)
        self.assertEqual(trainer.completed_updates, 0)
        self.assertEqual(trainer.attempted_windows, 1)
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], lr0)
        self.assertFalse(trainer.optimizer.state)
        self.assertTrue(all(torch.equal(p,old) and p.grad is None
                            for p,old in zip(policy.parameters(), p0)))
        ok = trainer.train_window((self.batch(0,1),))
        self.assertFalse(ok.skipped)
        self.assertEqual(ok.update, 1)
        self.assertEqual(ok.attempt, 2)
        self.assertEqual(ok.pair_count, 1)
        self.assertEqual(ok.micro_batches, 1)
        self.assertAlmostEqual(ok.lr, 0.0005)
        self.assertLessEqual(ok.clipped_grad_norm, 0.04000001)
        self.assertGreater(ok.grad_norm, ok.clipped_grad_norm)
        self.assertTrue(all(torch.equal(p,old) and p.grad is None for p,old in zip(ref.parameters(), r0)))

    def test_bad_metadata_rejected_without_updates(self):
        policy, ref = self.model(), self.reference()
        trainer = self.trainer(policy, ref)
        pair = self.batch(0,1)
        bad = replace(pair, chosen=replace(pair.chosen, assistant_candidate_mask=~pair.chosen.assistant_candidate_mask))
        with self.assertRaises(ValueError):
            trainer.train_window((pair,bad))
        self.assertEqual(trainer.completed_updates, 0)
        self.assertEqual(trainer.attempted_windows, 0)
        self.assertFalse(trainer.optimizer.state)
