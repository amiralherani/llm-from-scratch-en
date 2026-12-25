"""CH21: checking the data link and resuming the full training state."""
from dataclasses import replace
from pathlib import Path
import random
import tempfile
import unittest

import torch

from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.checkpoint_io import read_checkpoint, write_checkpoint
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_data import chunk_content_ids, pack_segments, collate_packed_rows
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.precision import PrecisionPolicy, LossScaler
from arabic_llm.training_checkpoint import (
    CheckpointBinding, DataCursor, fingerprint_windows,
    save_training_checkpoint, load_training_checkpoint)


def batch(doc_id, count=4, split="train", start=9):
    seg = chunk_content_ids(doc_id, range(start, start+count), vocab_size=768,
                            chunk_length=8, split=split)
    return collate_packed_rows(pack_segments(seg, context_length=16),
                               vocab_size=768, max_context=16, split=split)


class TrainingCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = ModelConfig("checkpoint_test", 768, 16, 16, 1, 2, 1, 8, 32,
                              "design_only")
        cls.plan = [
            [[batch("a", 2), batch("b", 4)], [batch("c", 1)]],
            [[batch("b", 4), batch("a", 2)], [batch("c", 1)]],
        ]
        sha, counts = fingerprint_windows(cls.plan)
        cls.binding = CheckpointBinding(cls.cfg, "1"*64, sha, counts, "2"*64)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "training.zip"
        self.edit = Path(self.temp.name) / "edited.zip"
        self.addCleanup(self.temp.cleanup)

    def engine(self, mode="fp32", *, scaler=None, groups=False, freeze=False,
               config=None, base=9999., eps=2e-5, backend="sdpa_math"):
        policy = PrecisionPolicy(mode)
        m = PackedDecoderLM(config or self.cfg, seed=77, dtype=policy.parameter_dtype,
                            base=base, eps=eps, backend=backend)
        params = list(m.parameters())
        if freeze:
            params.pop(0).requires_grad_(False)
        if groups:
            p = [{"params": params[1:][::-1], "weight_decay": .03, "lr": .001,
                  "initial_lr": .001, "betas": (.8,.9)},
                 {"params": params[:1], "eps": 2e-7, "lr": .002}]
        else:
            p = params
        opt = ReferenceAdamW(p, lr=.003)
        sch = WarmupCosineSchedule(4,1,.001,.0001)
        return AccumulationEngine(m,opt,sch,accumulation_steps=2,max_grad_norm=.7,
                                  precision=policy,scaler=scaler)

    def save(self, engine=None, cursor=None):
        e = engine or self.engine()
        save_training_checkpoint(self.path,e,self.binding,cursor or DataCursor(0,0))
        return e

    def load(self, path=None, binding=None, **kwargs):
        return load_training_checkpoint(path or self.path,binding or self.binding,**kwargs)

    def changed(self, edit):
        self.save()
        metadata,tensors=read_checkpoint(self.path)
        edit(metadata,tensors)
        write_checkpoint(self.edit,metadata,tensors)
        return self.edit

    def trained(self, **kwargs):
        e = self.engine(**kwargs)
        self.assertFalse(e.train_window(self.plan[0][0]).skipped)
        self.save(e,DataCursor(0,1))
        return e

    def edited_trained(self, edit):
        self.trained()
        metadata,tensors=read_checkpoint(self.path)
        edit(metadata,tensors)
        write_checkpoint(self.edit,metadata,tensors)
        return self.edit

    def assert_same(self,a,b):
        self.assertEqual(a.completed_updates,b.completed_updates)
        self.assertEqual(a.attempted_windows,b.attempted_windows)
        self.assertEqual(a.loss_scale,b.loss_scale)
        self.assertEqual(a.schedule,b.schedule)
        for (na,p),(nb,q) in zip(a.model.named_parameters(),b.model.named_parameters()):
            self.assertEqual(na,nb)
            self.assertEqual(p.dtype,q.dtype)
            self.assertTrue(torch.equal(p,q))
            self.assertIsNot(p,q)
            self.assertEqual(p.requires_grad,q.requires_grad)
            u,v=a.optimizer.state.get(p),b.optimizer.state.get(q)
            if u is None:
                self.assertIsNone(v)
            else:
                self.assertEqual(u["step"],v["step"])
                for field in ("exp_avg","exp_avg_sq"):
                    self.assertTrue(torch.equal(u[field],v[field]))
                    self.assertIsNot(u[field],v[field])

    def test_step_zero_fresh_restore_tied(self):
        e=self.save()
        r=self.load()
        self.assert_same(e,r.engine)
        self.assertEqual(r.cursor,DataCursor(0,0))
        self.assertEqual(r.binding,self.binding)
        self.assertIs(r.engine.model.lm_head_weight,r.engine.model.token_embedding.weight)
        self.assertFalse(r.engine.optimizer.state)
        self.assertTrue(all(p.grad is None for p in r.engine.model.parameters()))

    def test_exact_fp32_next_window(self):
        e=self.trained()
        r=self.load()
        self.assertEqual(e.train_window(self.plan[0][1]),r.engine.train_window(self.plan[0][1]))
        self.assert_same(e,r.engine)

    def test_exact_fp64_next_window(self):
        e=self.trained(mode="fp64")
        r=self.load()
        self.assertEqual(e.train_window(self.plan[0][1]),r.engine.train_window(self.plan[0][1]))
        self.assert_same(e,r.engine)

    def test_exact_bf16_next_window(self):
        e=self.trained(mode="bf16")
        r=self.load()
        self.assertEqual(e.train_window(self.plan[0][1]),r.engine.train_window(self.plan[0][1]))
        self.assert_same(e,r.engine)

    def test_named_group_order_and_options(self):
        e=self.trained(groups=True)
        r=self.load().engine
        self.assertEqual(e.optimizer.state_dict()["param_groups"],r.optimizer.state_dict()["param_groups"])
        self.assert_same(e,r)

    def test_frozen_param_preserved(self):
        e=self.trained(freeze=True)
        r=self.load().engine
        self.assert_same(e,r)
        self.assertFalse(r.model.token_embedding.weight.requires_grad)

    def test_model_geometry_mode_and_untied(self):
        cfg=replace(self.cfg,tie_embeddings=False)
        binding=replace(self.binding,config=cfg)
        e=self.engine(config=cfg,backend="sdpa_auto")
        e.model.eval()
        e.model.blocks[0].training=True
        save_training_checkpoint(self.path,e,binding,DataCursor(0,0))
        r=self.load(binding=binding).engine
        self.assertEqual((r.model.base,r.model.eps,r.model.backend),(9999.,2e-5,"sdpa_auto"))
        self.assertEqual([m.training for m in e.model.modules()],
                         [m.training for m in r.model.modules()])
        self.assertIsNot(r.model.lm_head_weight,r.model.token_embedding.weight)
        self.assert_same(e,r)

    def test_save_and_restore_python_torch_rng(self):
        random.seed(915)
        torch.manual_seed(123)
        random.gauss(0,1)  # Gaussian cache must survive.
        old_py,old_t=random.getstate(),torch.get_rng_state()
        self.save()
        self.assertEqual(random.getstate(),old_py)
        self.assertTrue(torch.equal(torch.get_rng_state(),old_t))
        expected=(random.random(),random.gauss(0,1),torch.rand(5))
        random.seed(1); torch.manual_seed(2)
        self.load()
        self.assertEqual((random.random(),random.gauss(0,1)),expected[:2])
        self.assertTrue(torch.equal(torch.rand(5),expected[2]))

    def test_restore_rng_false(self):
        self.save()
        random.seed(37); torch.manual_seed(71)
        old_py,old_t=random.getstate(),torch.get_rng_state()
        self.load(restore_rng=False)
        self.assertEqual(random.getstate(),old_py)
        self.assertTrue(torch.equal(torch.get_rng_state(),old_t))

    def test_skip_and_scaler_restore(self):
        e=self.engine(scaler=LossScaler(8,growth_interval=2))
        e.train_window(self.plan[0][0])
        hook=e.model.lm_head_weight.register_hook(lambda g: torch.full_like(g,float("inf")))
        self.assertTrue(e.train_window(self.plan[0][1]).skipped)
        hook.remove()
        self.save(e,DataCursor(1,0))
        r=self.load()
        self.assertEqual((r.engine.attempted_windows,r.engine.completed_updates),(2,1))
        self.assertEqual(r.cursor,DataCursor(1,0))
        self.assertEqual((r.engine.loss_scale,r.engine.scaler.growth_tracker),(4.,0))
        self.assertEqual(e.train_window(self.plan[1][0]),r.engine.train_window(self.plan[1][0]))
        self.assert_same(e,r.engine)

    def test_cursor_end_and_advance(self):
        cursor=DataCursor(0,0)
        for n in range(4):
            self.assertEqual(cursor.consumed(self.binding),n)
            cursor=cursor.advance(self.binding)
        self.assertEqual(cursor,DataCursor(2,0))
        self.assertEqual(cursor.consumed(self.binding),4)
        with self.assertRaises(ValueError):
            cursor.advance(self.binding)

    def test_cursor_noncanonical(self):
        for cursor in (DataCursor(0,2),DataCursor(2,1),DataCursor(3,0)):
            with self.subTest(cursor=cursor),self.assertRaises(ValueError):
                cursor.consumed(self.binding)
        with self.assertRaises(ValueError):
            DataCursor(True,0)

    def test_fingerprint_exact_and_order_sensitive(self):
        self.assertEqual(fingerprint_windows(self.plan),
                         (self.binding.order_sha256,self.binding.windows_per_epoch))
        alternative=[[list(reversed(self.plan[0][0])),self.plan[0][1]],self.plan[1]]
        self.assertNotEqual(fingerprint_windows(alternative)[0],self.binding.order_sha256)
        changed=[[[batch("a",2,start=12),batch("b",4)],self.plan[0][1]],self.plan[1]]
        self.assertNotEqual(fingerprint_windows(changed)[0],self.binding.order_sha256)

    def test_invalid_plan_empty_or_val(self):
        for plan in ([],[[]],[[[]]],[[[batch("v",split="val")]]]):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                fingerprint_windows(plan)

    def test_save_stale_cursor_rejects(self):
        e=self.engine();e.train_window(self.plan[0][0])
        with self.assertRaises(ValueError):
            self.save(e,DataCursor(0,0))
        self.assertFalse(self.path.exists())

    def test_expected_binding_mismatch(self):
        self.save()
        for binding in (replace(self.binding,data_sha256="3"*64),
                        replace(self.binding,order_sha256="3"*64),
                        replace(self.binding,run_sha256="3"*64),
                        replace(self.binding,windows_per_epoch=(4,)),
                        replace(self.binding,config=replace(self.cfg,profile="other"))):
            with self.subTest(binding=binding),self.assertRaisesRegex(ValueError,"binding mismatch"):
                self.load(binding=binding)

    def test_bad_binding_hash(self):
        with self.assertRaises(ValueError):
            replace(self.binding,data_sha256="a"*63)

    def test_save_bad_optimizer_state(self):
        e=self.trained()
        e.optimizer.state[next(e.model.parameters())]["step"]=2
        with self.assertRaisesRegex(ValueError,"optimizer step"):
            self.save(e,DataCursor(0,1))

    def test_save_bad_committed_lr(self):
        e=self.trained()
        e.optimizer.param_groups[0]["lr"]=.77
        with self.assertRaisesRegex(ValueError,"learning rate"):
            self.save(e,DataCursor(0,1))

    def test_save_active_hooks_rejects(self):
        e=self.engine()
        handle=e.model.token_embedding.weight.register_hook(lambda g:g)
        try:
            with self.assertRaisesRegex(ValueError,"hooks"):
                self.save(e)
        finally:
            handle.remove()

    def test_save_mixed_backend_rejects(self):
        e=self.engine()
        e.model.blocks[0].attention.rope.base=1001.
        with self.assertRaisesRegex(ValueError,"base/eps"):
            self.save(e)

    def test_bad_runtime_no_rng_mutation(self):
        p=self.changed(lambda m,t:m["runtime"].update(torch="invalid"))
        old_py,old_t=random.getstate(),torch.get_rng_state()
        with self.assertRaisesRegex(ValueError,"runtime mismatch"):
            self.load(p)
        self.assertEqual(random.getstate(),old_py)
        self.assertTrue(torch.equal(torch.get_rng_state(),old_t))

    def test_bad_tensor_dtype_and_rng_preserved(self):
        def edit(m,t):
            key=next(k for k in t if k.startswith("model/"))
            t[key]=t[key].double()
        p=self.changed(edit)
        old_py,old_t=random.getstate(),torch.get_rng_state()
        with self.assertRaisesRegex(ValueError,"tensor incompatible"):
            self.load(p)
        self.assertEqual(random.getstate(),old_py)
        self.assertTrue(torch.equal(torch.get_rng_state(),old_t))

    def test_bad_tensor_shape(self):
        def edit(m,t):
            key=next(k for k in t if k.startswith("model/"))
            t[key]=t[key].flatten()
        p=self.changed(edit)
        with self.assertRaisesRegex(ValueError,"tensor incompatible"):
            self.load(p)

    def test_missing_tensor(self):
        p=self.changed(lambda m,t:t.pop(next(k for k in t if k.startswith("model/"))))
        with self.assertRaisesRegex(ValueError,"missing tensor"):
            self.load(p)

    def test_extra_tensor(self):
        p=self.changed(lambda m,t:t.update(extra=torch.zeros(1)))
        with self.assertRaisesRegex(ValueError,"unexpected or missing"):
            self.load(p)

    def test_corrupt_optimizer_step_metadata(self):
        p=self.edited_trained(lambda m,t:m["optimizer"]["steps"].update(
            {next(iter(m["optimizer"]["steps"])):2}))
        with self.assertRaisesRegex(ValueError,"optimizer steps"):
            self.load(p)

    def test_negative_optimizer_second_moment(self):
        def edit(m,t):
            key=next(k for k in t if k.startswith("moment2/"))
            t[key]=-torch.ones_like(t[key])
        p=self.edited_trained(edit)
        with self.assertRaisesRegex(ValueError,"negative second moment"):
            self.load(p)

    def test_duplicate_optimizer_name_mapping(self):
        p=self.changed(lambda m,t:m["optimizer"]["groups"][0]["params"].append(
            m["optimizer"]["groups"][0]["params"][0]))
        with self.assertRaisesRegex(ValueError,"mapping"):
            self.load(p)

    def test_bad_python_rng(self):
        p=self.changed(lambda m,t:m.update(python_rng=[3,[],None]))
        old_py,old_t=random.getstate(),torch.get_rng_state()
        with self.assertRaisesRegex(ValueError,"Python RNG"):
            self.load(p)
        self.assertEqual(random.getstate(),old_py)
        self.assertTrue(torch.equal(torch.get_rng_state(),old_t))

    def test_bad_torch_rng(self):
        p=self.changed(lambda m,t:t.update({"rng/torch_cpu":torch.zeros(3,dtype=torch.uint8)}))
        with self.assertRaisesRegex(ValueError,"torch CPU RNG"):
            self.load(p)


if __name__ == "__main__":
    unittest.main()
