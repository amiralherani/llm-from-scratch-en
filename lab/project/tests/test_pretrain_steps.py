"""CH19: tests of the update loop, the split limits and the independence of evaluation."""
from dataclasses import replace
from pathlib import Path
from functools import partial
from unittest import TestCase, mock
import math

import torch
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.data_contract import load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import (
    PackedDataset, build_packed_dataset, chunk_content_ids, collate_packed_rows,
    make_packed_loader, pack_segments,
)
from arabic_llm.packed_decoder import PackedDecoderLM, packed_batch_nll
from arabic_llm.pretrain_steps import PretrainEngine, evaluate_packed

ROOT = Path(__file__).resolve().parents[1]


def batch(split="train", content=(11, 12, 13, 14)):
    # we put a short document next to a longer one, so that the test covers real padding.
    a = chunk_content_ids("a", list(content), vocab_size=768, chunk_length=5, split=split)
    b = chunk_content_ids("b", [21], vocab_size=768, chunk_length=5, split=split)
    rows = pack_segments((*a, *b), context_length=128, pack=False)
    return collate_packed_rows(rows, vocab_size=768, max_context=128, split=split)


def snapshot(model):
    return tuple(p.detach().clone() for p in model.parameters())


def modes(model):
    return tuple(m.training for m in model.modules())


class FalseLength:
    def __init__(self, n, batches):
        self.n, self.batches = n, batches

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(self.batches)


class PretrainStepTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                    tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")

    def make(self, *, steps=4, warmup=2, dtype=torch.float64, seed=41,
             optimizer=ReferenceAdamW):
        model = PackedDecoderLM(self.cfg, seed=seed, dtype=dtype)
        opt = optimizer(model.parameters(), lr=0.123, weight_decay=0.01)
        sched = WarmupCosineSchedule(steps, warmup, 0.001, 0.0001)
        return model, opt, sched, PretrainEngine(model, opt, sched)

    def assert_unchanged(self, model, old):
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(model.parameters(), old)))

    def test_update_matches_manual_torch_adamw(self):
        model, opt, sched, engine = self.make()
        ref = PackedDecoderLM(self.cfg, seed=41, dtype=torch.float64)
        ref_opt = torch.optim.AdamW(ref.parameters(), lr=sched.lr_at(1),
                                    weight_decay=0.01, foreach=False, fused=False)
        b = batch()
        old = snapshot(model)
        total, count = packed_batch_nll(ref, b)
        (total / count).backward()
        norm = math.sqrt(sum(float(p.grad.double().square().sum()) for p in ref.parameters()))
        ref_opt.step()
        with mock.patch.object(opt, "step", wraps=opt.step) as step:
            result = engine.train_step(b)
        step.assert_called_once_with()
        self.assertEqual(result.update, 1)
        self.assertEqual(engine.completed_updates, 1)
        self.assertEqual(result.lr, sched.lr_at(1))
        self.assertEqual(result.target_count, count)
        self.assertAlmostEqual(result.sum_nll, float(total.detach()), places=12)
        self.assertAlmostEqual(result.mean_nll, float(total.detach()) / count, places=12)
        self.assertAlmostEqual(result.grad_norm, norm, places=11)
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(model.parameters(), old)))
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p, q, atol=1e-12, rtol=1e-11)
            torch.testing.assert_close(p.grad, q.grad, atol=1e-12, rtol=1e-11)
        self.assertIs(model.lm_head_weight, model.token_embedding.weight)
        self.assertEqual(len(opt.state), len(tuple(model.parameters())))

    def test_lr_before_update_and_progress(self):
        model, opt, sched, engine = self.make()
        called = []
        original = opt.step

        def observe():
            called.append((engine.completed_updates, opt.param_groups[0]["lr"]))
            return original()

        with mock.patch.object(opt, "step", side_effect=observe):
            metrics = [engine.train_step(batch()) for _ in range(sched.total_steps)]
        self.assertEqual(called, [(i - 1, sched.lr_at(i)) for i in range(1, 5)])
        self.assertEqual([m.update for m in metrics], list(range(1, 5)))
        self.assertEqual(engine.completed_updates, 4)
        old = snapshot(model)
        with self.assertRaises(ValueError):
            engine.train_step(batch())
        self.assert_unchanged(model, old)

    def test_no_val_test_or_unnamed_training(self):
        model, opt, _, engine = self.make()
        old = snapshot(model)
        for split in ("val", "test", None):
            with self.subTest(split=split), self.assertRaises(ValueError):
                engine.train_step(batch(split))
        self.assertEqual(engine.completed_updates, 0)
        self.assertEqual(len(opt.state), 0)
        self.assert_unchanged(model, old)

    def test_changed_split_label_fails_provenance(self):
        model, _, _, engine = self.make()
        old = snapshot(model)
        with self.assertRaises(ValueError):
            engine.train_step(replace(batch("test"), split="train"))
        self.assert_unchanged(model, old)

    def test_changed_target_rejected_before_zero_grad(self):
        model, opt, _, engine = self.make()
        b = batch()
        b.labels[0, 0] = 23
        old = snapshot(model)
        with mock.patch.object(opt, "zero_grad", wraps=opt.zero_grad) as zero:
            with self.assertRaises(ValueError):
                engine.train_step(b)
        zero.assert_not_called()
        self.assert_unchanged(model, old)
        self.assertEqual(engine.completed_updates, 0)

    def test_missing_or_extra_parameter(self):
        model, _, sched, _ = self.make()
        params = list(model.parameters())
        for owned in (params[:-1], params + [torch.nn.Parameter(torch.zeros(1))]):
            with self.subTest(n=len(owned)), self.assertRaises(ValueError):
                PretrainEngine(model, torch.optim.AdamW(owned), sched)

    def test_duplicated_optimizer_parameter_rejected(self):
        model, opt, sched, engine = self.make()
        opt.param_groups[0]["params"].append(model.token_embedding.weight)
        with self.assertRaises(ValueError):
            PretrainEngine(model, opt, sched)
        with self.assertRaises(ValueError):
            engine.train_step(batch())

    def test_bad_initial_progress(self):
        model, opt, sched, _ = self.make()
        for steps in (-1, True, 5, 1.0):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                PretrainEngine(model, opt, sched, completed_updates=steps)
        engine = PretrainEngine(model, opt, sched, completed_updates=1)
        self.assertEqual(engine.train_step(batch()).update, 2)

    def test_low_precision_not_silently_enabled(self):
        model = PackedDecoderLM(self.cfg, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            PretrainEngine(model, torch.optim.AdamW(model.parameters()),
                           WarmupCosineSchedule(2, 1, 0.001))

    def test_autocast_and_no_grad_rejected(self):
        _, _, _, engine = self.make(dtype=torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(RuntimeError):
            engine.train_step(batch())
        with torch.no_grad(), self.assertRaises(RuntimeError):
            engine.train_step(batch())
        self.assertEqual(engine.completed_updates, 0)

    def test_missing_gradient_blocks_step(self):
        model, opt, _, engine = self.make()
        b = batch()
        old = snapshot(model)
        with mock.patch("arabic_llm.pretrain_steps.packed_batch_nll",
                        return_value=(model.token_embedding.weight.square().sum(), b.target_count)):
            with self.assertRaisesRegex(RuntimeError, "missing gradient"):
                engine.train_step(b)
        self.assert_unchanged(model, old)
        self.assertEqual(engine.completed_updates, 0)
        self.assertEqual(len(opt.state), 0)

    def test_nonfinite_gradient_blocks_update(self):
        model, opt, _, engine = self.make()
        old = snapshot(model)
        hook = model.token_embedding.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
        try:
            with self.assertRaises(FloatingPointError):
                engine.train_step(batch())
        finally:
            hook.remove()
        self.assert_unchanged(model, old)
        self.assertEqual(engine.completed_updates, 0)
        self.assertEqual(len(opt.state), 0)

    def test_failed_optimizer_does_not_advance_or_change_lr(self):
        model, opt, _, engine = self.make()
        model.eval()
        model.token_embedding.train()
        before = modes(model)
        lr = opt.param_groups[0]["lr"]
        old = snapshot(model)
        with mock.patch.object(opt, "step", side_effect=RuntimeError("mock failure")):
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                engine.train_step(batch())
        self.assertEqual(engine.completed_updates, 0)
        self.assertEqual(opt.param_groups[0]["lr"], lr)
        self.assertEqual(modes(model), before)
        self.assert_unchanged(model, old)

    def test_modes_restore_after_success_and_no_accumulation(self):
        model, opt, _, engine = self.make()
        model.eval()
        model.token_embedding.train()
        state = modes(model)
        for p in model.parameters():
            p.grad = torch.full_like(p, 1e7)
        result = engine.train_step(batch())
        self.assertLess(result.grad_norm, 1e5)
        self.assertEqual(modes(model), state)
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_epoch_aggregates_actual_tokens(self):
        model, _, _, engine = self.make()
        result = engine.train_epoch([batch(), batch(content=(11,))])
        self.assertEqual((result.first_update, result.last_update), (1, 2))
        self.assertEqual(result.target_count, sum(m.target_count for m in result.steps))
        self.assertEqual(result.sum_nll, math.fsum(m.sum_nll for m in result.steps))
        self.assertEqual(result.mean_nll, result.sum_nll / result.target_count)
        unweighted = sum(m.mean_nll for m in result.steps) / len(result.steps)
        self.assertNotAlmostEqual(unweighted, result.mean_nll, places=6)
        self.assertEqual(engine.completed_updates, 2)

    def test_epoch_preflight_budget_split_and_empty(self):
        model, opt, _, engine = self.make(steps=2, warmup=1)
        old = snapshot(model)
        for batches in ([batch()] * 3, [batch(), batch("test")], []):
            with self.subTest(n=len(batches)), self.assertRaises(ValueError):
                engine.train_epoch(batches)
        with self.assertRaises(TypeError):
            engine.train_epoch(iter([batch()]))
        self.assertEqual(engine.completed_updates, 0)
        self.assertEqual(len(opt.state), 0)
        self.assert_unchanged(model, old)

    def test_epoch_detects_wrong_iterable_length(self):
        for n, yielded in ((2, 1), (1, 2)):
            model, _, _, engine = self.make()
            with self.subTest(n=n, yielded=yielded), self.assertRaises(RuntimeError):
                engine.train_epoch(FalseLength(n, [batch()] * yielded))
            self.assertEqual(engine.completed_updates, 1)

    def test_duplicate_equal_length_loader_rows_cannot_pass_coverage(self):
        model, _, _, engine = self.make()
        for split in ("train", "val"):
            records = batch(split, content=(11,)).rows
            # both rows have length 2: counting the epoch's targets alone does not reveal the repetition.
            dataset = PackedDataset(records, 768, 128, split)
            collate = partial(collate_packed_rows, vocab_size=768,
                              max_context=128, split=split)
            loader = torch.utils.data.DataLoader(dataset, batch_sampler=[[0], [0]],
                                                 collate_fn=collate)
            with self.subTest(split=split), self.assertRaisesRegex(RuntimeError, "repeated"):
                if split == "train":
                    engine.train_epoch(loader)
                else:
                    evaluate_packed(model, loader)
        self.assertEqual(engine.completed_updates, 1)

    def test_eval_weighted_no_grad_and_restores_all_modes(self):
        model, _, _, engine = self.make()
        engine.train_step(batch())
        model.train()
        model.token_embedding.eval()
        before = modes(model)
        old = snapshot(model)
        grads = tuple(p.grad.clone() for p in model.parameters())
        batches = [batch("val"), batch("val", content=(9,))]
        with torch.no_grad():
            pairs = [packed_batch_nll(model, b) for b in batches]
        total, n = math.fsum(float(loss) for loss, _ in pairs), sum(c for _, c in pairs)
        seen_modes = []

        def observe(module, _args):
            seen_modes.append((module.training, torch.is_grad_enabled()))

        hook = model.register_forward_pre_hook(observe)
        try:
            result = evaluate_packed(model, batches)
        finally:
            hook.remove()
        self.assertEqual(result.batches, 2)
        self.assertEqual(result.target_count, n)
        self.assertAlmostEqual(result.sum_nll, total, places=12)
        self.assertAlmostEqual(result.mean_nll, total / n, places=12)
        self.assertAlmostEqual(result.perplexity, math.exp(total / n), places=10)
        self.assertEqual(seen_modes, [(False, False), (False, False)])
        self.assertEqual(modes(model), before)
        self.assert_unchanged(model, old)
        self.assertTrue(all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads)))

    def test_eval_rejects_train_test_none_and_empty(self):
        model, _, _, engine = self.make()
        for split in ("train", "test", None):
            with self.subTest(split=split), self.assertRaises(ValueError):
                evaluate_packed(model, [batch(split)])
        with self.assertRaises(ValueError):
            evaluate_packed(model, [])
        self.assertEqual(engine.completed_updates, 0)

    def test_eval_failure_restores_modes(self):
        model, _, _, _ = self.make()
        model.eval()
        model.token_embedding.train()
        before = modes(model)
        with self.assertRaises(ValueError):
            evaluate_packed(model, iter([batch("val"), batch("train")]))
        self.assertEqual(modes(model), before)

    def test_real_frozen_epoch_and_validation(self):
        data = load_frozen_data()
        train = build_packed_dataset(data, "train", context_length=128, chunk_length=32)
        val = build_packed_dataset(data, "val", context_length=128, chunk_length=32)
        kwargs = dict(max_slots=256, max_batch_size=4, seed=23, epoch=0)
        train_loader = make_packed_loader(train, **kwargs)
        val_loader = make_packed_loader(val, **kwargs)
        model, _, _, engine = self.make(steps=len(train_loader), warmup=0, dtype=torch.float32)
        with self.assertRaises(ValueError):
            engine.train_epoch(val_loader)
        self.assertEqual(engine.completed_updates, 0)
        result = engine.train_epoch(train_loader)
        self.assertEqual(result.target_count, train.target_count)
        self.assertEqual(engine.completed_updates, len(train_loader))
        self.assertEqual(result.last_update, len(train_loader))
        self.assertTrue(math.isfinite(result.mean_nll))
        evaluation = evaluate_packed(model, val_loader)
        self.assertEqual(evaluation.target_count, val.target_count)
        self.assertEqual(evaluation.batches, len(val_loader))
