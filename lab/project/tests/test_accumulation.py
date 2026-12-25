"""CH20: checking mathematical equivalence, the tail window, AMP and skipping."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest import TestCase, mock, skipUnless
import math

import torch

from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.amp_packed import mixed_packed_batch_nll, mixed_packed_logits
from arabic_llm.data_contract import load_frozen_data
from arabic_llm.gradients import global_grad_norm
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import (
    PackedDataset, PackedRow, build_packed_dataset, chunk_content_ids,
    collate_packed_rows, make_packed_loader, pack_segments,
)
from arabic_llm.packed_decoder import PackedDecoderLM, packed_batch_nll
from arabic_llm.precision import LossScaler, PrecisionPolicy
from arabic_llm.pretrain_steps import PretrainEngine, evaluate_packed

ROOT = Path(__file__).resolve().parents[1]


def batch(name="a", count=4, split="train"):
    content = list(range(11, 11 + count))
    seg = chunk_content_ids(name, content, vocab_size=768, chunk_length=16, split=split)
    rows = pack_segments(seg, context_length=128, pack=False)
    return collate_packed_rows(rows, vocab_size=768, max_context=128, split=split)


def state_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a,b))
    return a == b


def mode_states(model):
    return tuple(m.training for m in model.modules())


class FalseLength:
    def __init__(self, n, batches):
        self.n, self.batches = n, batches
    def __len__(self):
        return self.n
    def __iter__(self):
        return iter(self.batches)


class AccumulationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                    tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")

    def make(self, *, precision="fp64", accumulation_steps=2, steps=4, seed=72,
             max_grad_norm=None, scaler=None, device="cpu"):
        policy = PrecisionPolicy(precision)
        model = PackedDecoderLM(self.cfg, seed=seed, dtype=policy.parameter_dtype, device=device)
        opt = ReferenceAdamW(model.parameters(), lr=0.123, weight_decay=0.01)
        sched = WarmupCosineSchedule(steps, min(1, steps-1), 0.001, 0.0001)
        engine = AccumulationEngine(model, opt, sched, precision=policy,
                                    accumulation_steps=accumulation_steps,
                                    max_grad_norm=max_grad_norm, scaler=scaler)
        return model, opt, sched, engine

    def assert_model_close(self, a, b, atol=1e-12, rtol=1e-11):
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, atol=atol, rtol=rtol)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=atol, rtol=rtol)

    def test_unequal_microbatches_equal_full_combined_batch_fp64(self):
        model, opt, schedule, engine = self.make()
        ref, ref_opt, _, _ = self.make()
        b, c = batch("a", count=8), batch("b", count=1)
        combined = collate_packed_rows((*b.rows, *c.rows), vocab_size=768, max_context=128)
        pretrain = PretrainEngine(ref, ref_opt, schedule)
        target = pretrain.train_step(combined)
        result = engine.train_window([b, c])
        self.assertFalse(result.skipped)
        self.assertEqual(result.target_count, 11)
        self.assertEqual((result.micro_batches, result.processed_micro_batches), (2,2))
        self.assertEqual(result.update, 1)
        self.assertAlmostEqual(result.sum_nll, target.sum_nll, places=11)
        self.assertAlmostEqual(result.grad_norm, target.grad_norm, places=11)
        self.assert_model_close(model, ref)
        self.assertIs(model.lm_head_weight, model.token_embedding.weight)
        self.assertEqual(len(opt.state), len(tuple(model.parameters())))

    def test_wrong_equal_microbatch_mean_differs_from_token_weighting(self):
        model, _, _, engine = self.make()
        wrong, _, _, _ = self.make()
        b, c = batch("a", count=8), batch("b", count=1)
        nll_b, n_b = packed_batch_nll(wrong, b)
        nll_c, n_c = packed_batch_nll(wrong, c)
        ((nll_b/n_b + nll_c/n_c)/2).backward()
        result = engine.train_window([b, c])
        self.assertAlmostEqual(result.mean_nll, float((nll_b+nll_c).detach())/(n_b+n_c), places=11)
        self.assertGreater(float((model.token_embedding.weight.grad-wrong.token_embedding.weight.grad).abs().max()), 1e-4)

    def test_single_microbatch_matches_ch19_fp32(self):
        model, _, schedule, engine = self.make(precision="fp32", accumulation_steps=1)
        ref, ref_opt, _, _ = self.make(precision="fp32", accumulation_steps=1)
        prior = PretrainEngine(ref, ref_opt, schedule)
        for i in range(2):
            b = batch(str(i))
            new, old = engine.train_window([b]), prior.train_step(b)
            self.assertEqual((new.update,new.lr,new.target_count), (old.update,old.lr,old.target_count))
            self.assertAlmostEqual(new.grad_norm, old.grad_norm, places=5)
        self.assert_model_close(model, ref, atol=0, rtol=0)

    def test_unscale_before_clip_and_keep_master_grads(self):
        model, _, _, engine = self.make(max_grad_norm=0.08, scaler=LossScaler(init_scale=16))
        ref, _, _, ref_engine = self.make()
        b, c = batch("a", 7), batch("b", 1)
        raw = ref_engine.train_window([b,c])
        result = engine.train_window([b,c])
        self.assertGreater(raw.grad_norm, 0.08)
        self.assertAlmostEqual(result.grad_norm, raw.grad_norm, places=11)
        self.assertAlmostEqual(result.clipped_grad_norm, 0.08, places=12)
        self.assertAlmostEqual(global_grad_norm(model.parameters()), 0.08, places=12)
        for p,q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad * (0.08/raw.grad_norm), atol=1e-13, rtol=1e-11)

    def test_tail_epoch_schedules_actual_windows(self):
        _, opt, sched, engine = self.make(accumulation_steps=3, steps=2)
        batches = [batch(str(i), i+1) for i in range(5)]
        calls = []
        original = opt.step
        def observe():
            calls.append((engine.completed_updates, opt.param_groups[0]["lr"]))
            original()
        with mock.patch.object(opt, "step", side_effect=observe):
            epoch = engine.train_epoch(batches)
        self.assertEqual(calls, [(0,sched.lr_at(1)),(1,sched.lr_at(2))])
        self.assertEqual([m.micro_batches for m in epoch.windows], [3,2])
        self.assertEqual(epoch.target_count, sum(b.target_count for b in batches))
        self.assertEqual(epoch.updated_target_count, epoch.target_count)
        self.assertEqual(epoch.skipped_target_count, 0)
        self.assertEqual((epoch.first_update,epoch.last_update), (1,2))
        self.assertEqual(epoch.mean_nll, epoch.sum_nll / epoch.target_count)

    def test_loss_scale_skip_keeps_existing_state_and_retry_uses_same_lr(self):
        scaler=LossScaler(init_scale=8,growth_interval=1)
        model,opt,sched,eng=self.make(precision="fp32", scaler=scaler)
        first=eng.train_window([batch()])
        self.assertEqual((first.scale_before,first.scale_after), (8,16))
        before=deepcopy(model.state_dict())
        state=deepcopy(opt.state_dict())
        model.eval(); model.token_embedding.train()
        modes=mode_states(model)
        h=model.token_embedding.weight.register_hook(lambda g: torch.full_like(g,float("inf")))
        try:
            skipped=eng.train_window([batch("a"),batch("b",1)])
        finally:
            h.remove()
        self.assertTrue(skipped.skipped)
        self.assertEqual((skipped.update,skipped.attempt,skipped.lr), (None,2,sched.lr_at(2)))
        self.assertEqual((skipped.scale_before,skipped.scale_after), (16,8))
        self.assertTrue(state_equal(before,model.state_dict()))
        self.assertTrue(state_equal(state,opt.state_dict()))
        self.assertEqual(mode_states(model),modes)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual((eng.completed_updates,eng.attempted_windows),(1,2))
        retry=eng.train_window([batch("a"),batch("b",1)])
        self.assertEqual((retry.update,retry.attempt,retry.lr),(2,3,skipped.lr))
        self.assertEqual((retry.scale_before,retry.scale_after),(8,16))

    def test_nonfinite_without_scaler_skips_cleanly(self):
        model,opt,_,eng=self.make()
        before=deepcopy(model.state_dict())
        h=model.token_embedding.weight.register_hook(lambda g: torch.full_like(g,float("nan")))
        try:
            result=eng.train_window([batch()])
        finally:
            h.remove()
        self.assertTrue(result.skipped)
        self.assertEqual((result.scale_before,result.scale_after),(1,1))
        self.assertEqual(eng.completed_updates,0)
        self.assertEqual(eng.attempted_windows,1)
        self.assertTrue(state_equal(before,model.state_dict()))
        self.assertFalse(opt.state)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_optimizer_candidate_overflow_is_transactional(self):
        model,opt,_,eng=self.make(precision="fp32")
        old=deepcopy(model.state_dict()); state=deepcopy(opt.state_dict())
        h=model.token_embedding.weight.register_hook(lambda g: torch.full_like(g,1e30))
        try:
            result=eng.train_window([batch()])
        finally:
            h.remove()
        self.assertTrue(result.skipped)
        self.assertIn("optimizer candidate", result.skip_reason)
        self.assertTrue(state_equal(old,model.state_dict()))
        self.assertTrue(state_equal(state,opt.state_dict()))
        self.assertEqual(eng.completed_updates,0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_forward_failure_numeric_skip_and_restores_modes(self):
        model,opt,_,eng=self.make()
        model.eval(); model.token_embedding.train()
        modes=mode_states(model); old=deepcopy(model.state_dict())
        # the CH18 error source raises ValueError on a non-finite value.
        with mock.patch.object(model, "forward_batch", side_effect=ValueError("logits contains nonfinite values")):
            result=eng.train_window([batch()])
        self.assertTrue(result.skipped)
        self.assertEqual(result.processed_micro_batches,0)
        self.assertIsNone(result.sum_nll)
        self.assertIsNone(result.mean_nll)
        self.assertEqual(mode_states(model),modes)
        self.assertTrue(state_equal(old,model.state_dict()))
        self.assertFalse(opt.state)

    def test_missing_gradient_rejected_not_disguised_as_overflow(self):
        model,opt,_,eng=self.make()
        b=batch()
        total=model.token_embedding.weight.square().sum()
        with mock.patch("arabic_llm.accumulation._loss",
                        return_value=(total,b.target_count,float(total.detach()))):
            with self.assertRaisesRegex(RuntimeError,"missing gradient"):
                eng.train_window([b])
        self.assertEqual((eng.completed_updates,eng.attempted_windows),(0,0))
        self.assertFalse(opt.state)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_structural_forward_error_is_not_swallowed(self):
        model,_,_,eng=self.make()
        with mock.patch.object(model,"forward_batch",side_effect=ValueError("bad dimensions")):
            with self.assertRaisesRegex(ValueError,"bad dimensions"):
                eng.train_window([batch()])
        self.assertEqual(eng.attempted_windows,0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_window_preflight_all_batches_before_backward(self):
        model,opt,_,eng=self.make()
        before=deepcopy(model.state_dict())
        for split in ("val","test",None):
            with self.subTest(split=split):
                with mock.patch.object(model,"forward_batch",wraps=model.forward_batch) as forward:
                    with self.assertRaises(ValueError):
                        eng.train_window([batch(),batch("b",split=split)])
                    forward.assert_not_called()
        corrupted=replace(batch("b",split="test"),split="train")
        with self.assertRaises(ValueError):
            eng.train_window([batch(),corrupted])
        self.assertEqual((eng.completed_updates,eng.attempted_windows),(0,0))
        self.assertTrue(state_equal(before,model.state_dict()))
        self.assertFalse(opt.state)

    def test_window_lengths_and_schedule_preflight(self):
        model,_,_,eng=self.make(steps=1)
        for b in ([], [batch()]*3):
            with self.assertRaises(ValueError):
                eng.train_window(b)
        with self.assertRaises(ValueError):
            eng.train_epoch([batch()]*3)
        eng.train_window([batch()])
        before=deepcopy(model.state_dict())
        with self.assertRaises(ValueError):
            eng.train_window([batch()])
        self.assertEqual(eng.attempted_windows,1)
        self.assertTrue(state_equal(before,model.state_dict()))

    def test_epoch_all_skips_separate_target_count(self):
        model,_,_,eng=self.make(accumulation_steps=2,steps=2)
        batches=[batch(str(i),i+1) for i in range(3)]
        h=model.token_embedding.weight.register_hook(lambda g: torch.full_like(g,float("inf")))
        try:
            epoch=eng.train_epoch(batches)
        finally:
            h.remove()
        self.assertEqual(epoch.target_count,sum(b.target_count for b in batches))
        self.assertEqual(epoch.target_count,epoch.skipped_target_count)
        self.assertEqual(epoch.updated_target_count,0)
        self.assertEqual((epoch.successful_updates,epoch.skipped_windows),(0,2))
        self.assertEqual(epoch.sum_nll,0)
        self.assertIsNone(epoch.mean_nll)
        self.assertIsNone(epoch.first_update)
        self.assertIsNone(epoch.last_update)
        self.assertEqual((eng.completed_updates,eng.attempted_windows),(0,2))
        self.assertEqual(epoch.windows[0].lr,epoch.windows[1].lr)

    def test_epoch_mixed_success_skip_target_accounting(self):
        model,_,_,eng=self.make(accumulation_steps=1,steps=3)
        batches=[batch(str(i),i+1) for i in range(3)]
        calls=[0]
        def inject_first(g):
            calls[0]+=1
            return torch.full_like(g, float("nan")) if calls[0]==1 else g
        h=model.token_embedding.weight.register_hook(inject_first)
        try:
            epoch=eng.train_epoch(batches)
        finally:
            h.remove()
        self.assertEqual((epoch.skipped_windows,epoch.successful_updates),(1,2))
        self.assertEqual(epoch.skipped_target_count,batches[0].target_count)
        self.assertEqual(epoch.updated_target_count,sum(b.target_count for b in batches[1:]))
        self.assertEqual(epoch.sum_nll,math.fsum(w.sum_nll for w in epoch.windows[1:]))
        self.assertEqual([w.update for w in epoch.windows],[None,1,2])

    def test_epoch_iterable_length_lies_raises_and_does_not_drop_silently(self):
        for n, yielded in ((3,2),(2,3)):
            _,_,_,eng=self.make(accumulation_steps=2)
            with self.subTest(n=n,yielded=yielded),self.assertRaises(RuntimeError):
                eng.train_epoch(FalseLength(n,[batch()]*yielded))
            self.assertEqual(eng.completed_updates,1)
        _,_,_,eng=self.make()
        with self.assertRaises(TypeError):
            eng.train_epoch(iter([batch()]))

    def test_duplicate_loader_rows_detected_before_window_update(self):
        _,_,_,eng=self.make()
        dataset=PackedDataset((*batch("a",1).rows,*batch("b",1).rows),768,128,"train")
        collator=partial(collate_packed_rows,vocab_size=768,max_context=128,split="train")
        loader=torch.utils.data.DataLoader(dataset,batch_sampler=[[0],[0]],collate_fn=collator)
        with self.assertRaisesRegex(RuntimeError,"repeated"):
            eng.train_epoch(loader)
        self.assertEqual(eng.completed_updates,0)

    def test_strict_optimizer_and_policy(self):
        model,opt,sched,_=self.make(precision="fp32")
        with self.assertRaises(TypeError):
            AccumulationEngine(model,torch.optim.AdamW(model.parameters()),sched)
        for kwargs in (
            {"accumulation_steps":0}, {"max_grad_norm":float("nan")},
            {"max_grad_norm":0}, {"completed_updates":1},
            {"precision":"fp64"}, {"precision":"fp16"},
            {"precision":"bf16","scaler":LossScaler()},
        ):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                AccumulationEngine(model,opt,sched,**kwargs)

    def test_external_autocast_and_no_grad_rejected(self):
        _,_,_,eng=self.make(precision="fp32")
        with torch.autocast("cpu",dtype=torch.bfloat16),self.assertRaises(RuntimeError):
            eng.train_window([batch()])
        with torch.no_grad(),self.assertRaises(RuntimeError):
            eng.train_window([batch()])

    def test_bf16_real_projection_and_fp32_loss_master_grads(self):
        model,_,_,eng=self.make(precision="bf16")
        b=batch("a",4)
        import arabic_llm.amp_packed as implementation
        seen=[]
        original=implementation._project
        def observe(*args,**kwargs):
            value=original(*args,**kwargs)
            seen.append(value.dtype)
            return value
        with mock.patch.object(implementation,"_project",side_effect=observe):
            logits=mixed_packed_logits(model,b,eng.precision)
        self.assertEqual(len(seen),7*self.cfg.n_layers+1)
        self.assertTrue(all(dtype==torch.bfloat16 for dtype in seen))
        self.assertEqual(logits.dtype,torch.bfloat16)
        self.assertEqual(logits.shape,(*b.input_ids.shape,self.cfg.vocab_size))
        total,n=mixed_packed_batch_nll(model,b,eng.precision)
        self.assertEqual(total.dtype,torch.float32)
        self.assertEqual(n,b.target_count)
        result=eng.train_window([b,batch("b",1)])
        self.assertFalse(result.skipped)
        self.assertTrue(all(p.dtype==p.grad.dtype==torch.float32 for p in model.parameters()))
        self.assertIs(model.token_embedding.weight,model.lm_head_weight)
        self.assertEqual((result.scale_before,result.scale_after),(1,1))

    def test_bf16_packed_segments_isolation_and_padding(self):
        model,_,_,eng=self.make(precision="bf16")
        a=batch("a",4).rows[0].segments[0]
        b=batch("b",1).rows[0].segments[0]
        c=batch("c",1).rows[0].segments[0]
        packed=collate_packed_rows([PackedRow((a,b)),PackedRow((c,))],vocab_size=768,max_context=128)
        logits=mixed_packed_logits(model,packed,eng.precision)
        independent=collate_packed_rows([PackedRow((b,))],vocab_size=768,max_context=128)
        separate=mixed_packed_logits(model,independent,eng.precision)
        torch.testing.assert_close(logits[0,a.length:a.length+b.length],separate[0],atol=0.04,rtol=0.04)
        self.assertTrue(torch.equal(logits[1,c.length:],torch.zeros_like(logits[1,c.length:])))
        # changing the content of document a does not change b inside the same row.
        a2=batch("alternate",4).rows[0].segments[0]
        a2=replace(a2,input_ids=(a2.input_ids[0],99,*a2.input_ids[2:]),
                   labels=(99,*a2.labels[1:]))
        changed=collate_packed_rows([PackedRow((a2,b)),PackedRow((c,))],vocab_size=768,max_context=128)
        changed_logits=mixed_packed_logits(model,changed,eng.precision)
        torch.testing.assert_close(logits[0,a.length:],changed_logits[0,a.length:],atol=0,rtol=0)

    def test_real_frozen_data_epoch_with_tail_and_eval(self):
        data=load_frozen_data()
        train=build_packed_dataset(data,"train",context_length=128,chunk_length=32)
        val=build_packed_dataset(data,"val",context_length=128,chunk_length=32)
        args=dict(max_slots=256,max_batch_size=4,seed=9,epoch=0)
        train_loader=make_packed_loader(train,**args)
        val_loader=make_packed_loader(val,**args)
        steps=(len(train_loader)+2)//3
        model,_,_,eng=self.make(precision="fp32",accumulation_steps=3,steps=steps,max_grad_norm=1)
        with self.assertRaises(ValueError):
            eng.train_epoch(val_loader)
        epoch=eng.train_epoch(train_loader)
        self.assertEqual(epoch.target_count,train.target_count)
        self.assertEqual(epoch.attempted_windows,steps)
        self.assertEqual(epoch.successful_updates,steps)
        self.assertEqual(epoch.windows[-1].micro_batches,(len(train_loader)-1)%3+1)
        self.assertEqual(evaluate_packed(model,val_loader).target_count,val.target_count)

    @skipUnless(torch.cuda.is_available(),"CUDA unavailable; FP16 path not executed on CPU")
    def test_cuda_fp16_actual_logits_with_fp32_master(self):
        model,_,_,eng=self.make(precision="fp16",device="cuda",scaler=LossScaler(init_scale=8))
        b=batch().to("cuda")
        self.assertEqual(mixed_packed_logits(model,b,eng.precision).dtype,torch.float16)
        result=eng.train_window([b])
        self.assertFalse(result.skipped)
        self.assertTrue(all(p.dtype==torch.float32 for p in model.parameters()))
