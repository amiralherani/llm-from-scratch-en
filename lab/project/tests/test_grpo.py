"""CH28: independent mathematical tests and an update/skip test with a real model."""
from dataclasses import replace
import copy
import math
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_template import encode_prompt
from arabic_llm.grpo import GRPOTrainer, grpo_objective
from arabic_llm.grpo_rollout import (
    RolloutGroup, RolloutSample, cache_rollout_logprobs, collate_rollout_groups,
)
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.rlvr_data import load_rlvr_splits
from arabic_llm.rlvr_reward import score_completion
from arabic_llm.tensor_batch import load_frozen_tokenizer

ROOT = Path(__file__).resolve().parents[1]
DTYPE = torch.float64


class GRPOObjectiveTests(TestCase):
    def test_ratio_one_zero_loss_but_nonzero_gradient(self):
        new = torch.full((2, 3, 3), -5., dtype=DTYPE, requires_grad=True)
        old = new.detach().clone().requires_grad_()
        ref = old.detach().clone().requires_grad_()
        rewards = torch.tensor([[1., 0., 0.], [1., 1., 1.]], dtype=DTYPE,
                               requires_grad=True)
        mask = torch.tensor([[[1, 1, 1], [1, 0, 0], [1, 1, 0]],
                             [[1, 1, 0], [1, 1, 1], [1, 1, 0]]], dtype=torch.bool)
        terms = grpo_objective(new, old, ref, mask, rewards)
        self.assertEqual((terms.active_groups, terms.total_groups), (1, 2))
        self.assertAlmostEqual(terms.loss.item(), 0., places=14)
        self.assertEqual(terms.kl.item(), 0.)
        self.assertEqual(terms.clip_fraction, 0.)
        # the population standard deviation, not the unbiased standard deviation.
        std = math.sqrt(2) / 3
        wanted = torch.tensor([[(2/3)/(std+1e-6), (-1/3)/(std+1e-6),
                                (-1/3)/(std+1e-6)], [0, 0, 0]], dtype=DTYPE)
        torch.testing.assert_close(terms.advantages, wanted, atol=1e-13, rtol=1e-13)
        terms.loss.backward()
        oracle = torch.zeros_like(new)
        for g in range(3):
            oracle[0, g, mask[0,g]] = -wanted[0,g] / (3*int(mask[0,g].sum()))
        torch.testing.assert_close(new.grad, oracle, rtol=1e-12, atol=1e-12)
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNone(rewards.grad)

    def test_clipping_positive_and_negative_branches_and_gradients(self):
        ratios = torch.tensor([[[1.5, .5], [.5, 1.5]]], dtype=DTYPE)
        old = torch.full_like(ratios, -5.)
        new = (old + ratios.log()).requires_grad_()
        ref = new.detach().clone()
        reward = torch.tensor([[1, 0]])
        terms = grpo_objective(new, old, ref, torch.ones_like(new, dtype=torch.bool),
                               reward, beta=0.)
        a = .5 / (.5 + 1e-6)
        self.assertAlmostEqual(terms.policy_loss.item(), .15*a, places=12)
        self.assertEqual(terms.clip_fraction, 1.)
        terms.loss.backward()
        oracle = torch.tensor([[[0., -.5*a/4], [0., 1.5*a/4]]], dtype=DTYPE)
        torch.testing.assert_close(new.grad, oracle, rtol=1e-12, atol=1e-12)

    def test_unequal_length_independent_scalar_oracle_and_padding(self):
        reward = torch.tensor([[1, 0], [0, 1], [1, 1]])
        mask = torch.tensor([[[1, 1, 0], [1, 0, 0]],
                             [[1, 1, 1], [1, 1, 0]],
                             [[1, 0, 0], [1, 1, 0]]], dtype=torch.bool)
        old = torch.full(mask.shape, -5., dtype=DTYPE)
        new_values = torch.tensor([[[-4.8, -5.1, 0.], [-5.4, 0., 0.]],
                                   [[-5.2, -5.5, -4.7], [-5.3, -4.6, 0.]],
                                   [[-2., 0., 0.], [-1., -2., 0.]]], dtype=DTYPE)
        ref = torch.full_like(old, -6.)
        # the exponent of padding or of inactive groups is not allowed to pollute the loss.
        old[~mask], new_values[~mask], ref[~mask] = -torch.inf, torch.nan, torch.inf
        old[2][mask[2]] = -1000.
        new = new_values.requires_grad_()
        terms = grpo_objective(new, old, ref, mask, reward, beta=.17)
        a = .5 / (.5 + 1e-6)
        policy_means, kl_means, clip_means = [], [], []
        for b in (0, 1):
            for g in (0, 1):
                adv = a if reward[b,g].item() == 1 else -a
                surrogate, kl, clipped = [], [], []
                for token in range(3):
                    if mask[b,g,token]:
                        ratio = math.exp(new[b,g,token].item()-old[b,g,token].item())
                        clipped_ratio = min(1.2, max(.8, ratio))
                        surrogate.append(-min(ratio*adv, clipped_ratio*adv))
                        x = ref[b,g,token].item()-new[b,g,token].item()
                        kl.append(math.exp(x) - x - 1)
                        clipped.append(int(not .8 <= ratio <= 1.2))
                policy_means.append(math.fsum(surrogate)/len(surrogate))
                kl_means.append(math.fsum(kl)/len(kl))
                clip_means.append(math.fsum(clipped)/len(clipped))
        policy_loss = math.fsum(policy_means)/4
        kl_loss = math.fsum(kl_means)/4
        self.assertAlmostEqual(terms.policy_loss.item(), policy_loss, places=13)
        self.assertAlmostEqual(terms.kl.item(), kl_loss, places=13)
        self.assertAlmostEqual(terms.loss.item(), policy_loss + .17*kl_loss, places=13)
        self.assertAlmostEqual(terms.clip_fraction, math.fsum(clip_means)/4)
        terms.loss.backward()
        self.assertTrue(torch.isfinite(new.grad).all().item())
        self.assertTrue((new.grad[~mask] == 0).all().item())
        self.assertTrue((new.grad[2] == 0).all().item())

    def test_sampled_kl_near_zero_stable_value_and_gradient(self):
        # close to zero, where exp(x)-1 may lose precision.
        new = torch.full((1,2,1), -3., dtype=DTYPE, requires_grad=True)
        old = new.detach().clone()
        ref = old + 1e-8
        x = ref[0,0,0].item()-new[0,0,0].item()
        terms = grpo_objective(new, old, ref, torch.ones_like(new, dtype=torch.bool),
                               torch.tensor([[1,0]]), beta=1.)
        self.assertAlmostEqual(terms.kl.item()/(x*x/2), 1., places=6)
        terms.kl.backward()
        oracle = torch.full_like(new, -math.expm1(x)/2)
        torch.testing.assert_close(new.grad, oracle, atol=1e-15, rtol=1e-9)

    def test_all_correct_and_all_wrong_are_no_signal(self):
        new = torch.full((2,2,1), -2., dtype=DTYPE, requires_grad=True)
        old = torch.full_like(new, -1000.)
        ref = torch.full_like(new, -3.)
        terms = grpo_objective(new, old, ref, torch.ones_like(new, dtype=torch.bool),
                               torch.tensor([[1,1],[0,0]]))
        self.assertEqual(terms.active_groups, 0)
        self.assertEqual(terms.total_groups, 2)
        for name in ("loss", "kl", "policy_loss", "clip_fraction"):
            self.assertIsNone(getattr(terms, name))
        self.assertTrue((terms.advantages == 0).all().item())

    def test_reject_malformed_and_numeric_overflow(self):
        new = torch.full((1,2,2), -3., dtype=DTYPE)
        mask = torch.ones_like(new, dtype=torch.bool)
        rewards = torch.tensor([[0,1]])
        for n,o,r in [
            (torch.full_like(new,float("nan")), torch.full_like(new,-3.), torch.full_like(new,-3.)),
            (torch.full_like(new,1.), torch.full_like(new,-3.), torch.full_like(new,-3.)),
            (torch.full_like(new,-1.), torch.full_like(new,-1000.), torch.full_like(new,-1.)),
            (torch.full_like(new,-1000.), torch.full_like(new,-1000.), torch.full_like(new,-1.)),
        ]:
            with self.subTest(n=n[0,0,0].item(), o=o[0,0,0].item(), r=r[0,0,0].item()):
                with self.assertRaises(FloatingPointError):
                    grpo_objective(n,o,r,mask,rewards)
        for args, kwargs in [
            ((new,new,new,mask.float(),rewards), {}),
            ((new,new,new,mask & False,rewards), {}),
            ((new,new,new,mask,torch.tensor([[0,.1]])), {}),
            ((new,new,new.float(),mask,rewards), {}),
            ((new[:,:,:1],new,new,mask,rewards), {}),
            ((new,new,new,mask,rewards), {"beta":float("nan")}),
            ((new,new,new,mask,rewards), {"clip_epsilon":1.}),
            ((new,new,new,mask,rewards), {"adv_epsilon":0.}),
        ]:
            with self.assertRaises((ValueError,TypeError)):
                grpo_objective(*args,**kwargs)


class GRPOTrainerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_frozen_tokenizer()
        cls.config = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                       tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
        cls.record = load_rlvr_splits(ROOT).splits["train"][0]

    def fixtures(self, *, mixed=True):
        """Hand-made samples for the deterministic test only; they take no part in the real training experiment."""
        policy = PackedDecoderLM(self.config, seed=1028)
        old = copy.deepcopy(policy).eval().requires_grad_(False)
        ref = copy.deepcopy(policy).eval().requires_grad_(False)
        p = encode_prompt(self.tok, self.record.messages, max_tokens=self.config.context_length).ids
        expected = self.record.expected
        values = [expected, expected+1] if mixed else [expected+1, expected+2]
        samples = []
        for i,val in enumerate(values):
            ids = (*self.tok.encode(str(val)), self.tok.EOS_ID)
            score = score_completion(self.tok, ids, self.record.spec, stop_reason="eos")
            samples.append(RolloutSample(ids, 100+i, "eos", score))
        group = RolloutGroup(self.record.id, p, tuple(samples))
        raw = collate_rollout_groups((group,), (self.record,), self.tok,
                                     max_context=self.config.context_length,
                                     group_size=2, max_new_tokens=8)
        batch = cache_rollout_logprobs(raw, old, ref)
        opt = ReferenceAdamW(policy.parameters(), lr=.01, weight_decay=.1)
        schedule = WarmupCosineSchedule(3, 0, .002, .0002)
        trainer = GRPOTrainer(policy, ref, opt, schedule, beta=.1)
        return policy, old, ref, batch, opt, trainer

    @staticmethod
    def snapshot(model, optimizer):
        return ({k:v.detach().clone() for k,v in model.state_dict().items()},
                copy.deepcopy(optimizer.state_dict()))

    def assert_state_equal(self, before, model, optimizer):
        weights, optim = before
        for name,val in model.state_dict().items():
            self.assertTrue(torch.equal(weights[name],val), name)
        actual = optimizer.state_dict()
        self.assertEqual(optim["param_groups"],actual["param_groups"])
        self.assertEqual(set(optim["state"]),set(actual["state"]))
        for k,vs in optim["state"].items():
            for field,value in vs.items():
                if isinstance(value,torch.Tensor):
                    self.assertTrue(torch.equal(value, actual["state"][k][field]), field)
                else:
                    self.assertEqual(value,actual["state"][k][field])

    def test_real_update_then_no_signal_preserves_weights_momentum_and_clock(self):
        policy, old, ref, batch, opt, trainer = self.fixtures()
        before = self.snapshot(policy,opt)
        original_ref = {k:v.clone() for k,v in ref.state_dict().items()}
        self.assertTrue(policy.training)
        result = trainer.step(batch)
        self.assertTrue(result["updated"], result)
        self.assertEqual(result["attempted_steps"],1)
        self.assertEqual(result["successful_steps"],1)
        self.assertEqual(result["active_groups"],1)
        self.assertEqual(result["lr"], trainer.schedule.lr_at(1))
        self.assertAlmostEqual(result["policy_loss"],0.,places=12)
        self.assertAlmostEqual(result["kl"],0.,places=12)
        self.assertEqual(result["clip_fraction"],0.)
        self.assertGreater(result["grad_norm"],0.)
        self.assertTrue(policy.training)
        self.assertTrue(any(not torch.equal(v, before[0][k]) for k,v in policy.state_dict().items()))
        self.assertTrue(opt.state)
        for name,val in ref.state_dict().items():
            self.assertTrue(torch.equal(val, original_ref[name]))
        self.assertTrue(all(p.grad is None for p in ref.parameters()))

        _, _, _, no_signal, _, _ = self.fixtures(mixed=False)
        stable = self.snapshot(policy,opt)
        with patch("arabic_llm.grpo.action_logprobs", side_effect=AssertionError("forward on no signal")):
            skipped = trainer.step(no_signal)
        self.assertFalse(skipped["updated"])
        self.assertEqual(skipped["skip_reason"],"no_signal")
        self.assertEqual(skipped["active_groups"],0)
        self.assertEqual(skipped["attempted_steps"],2)
        self.assertEqual(skipped["successful_steps"],1)
        self.assertIsNone(skipped["lr"])
        self.assertIsNone(skipped["loss"])
        self.assert_state_equal(stable,policy,opt)

        # an intentional replay in the test: it proves that the schedule advances on update success only.
        result = trainer.step(batch)
        self.assertTrue(result["updated"], result)
        self.assertEqual(result["lr"],trainer.schedule.lr_at(2))
        self.assertEqual((trainer.attempted_steps, trainer.successful_steps),(3,2))

    def test_nonfinite_forward_and_gradient_do_not_commit(self):
        policy, _, _, batch, opt, trainer = self.fixtures()
        for mechanism in ("forward","gradient"):
            stable = self.snapshot(policy,opt)
            if mechanism == "forward":
                bad = batch.old_logprobs.clone()
                bad[batch.action_mask] = float("nan")
                with patch("arabic_llm.grpo.action_logprobs", return_value=bad):
                    result = trainer.step(batch)
            else:
                p = next(policy.parameters())
                hook = p.register_hook(lambda g: torch.full_like(g, float("inf")))
                try:
                    result = trainer.step(batch)
                finally:
                    hook.remove()
            self.assertFalse(result["updated"])
            self.assertIn(mechanism, result["skip_reason"])
            self.assertEqual(result["successful_steps"],0)
            self.assert_state_equal(stable,policy,opt)
            self.assertTrue(all(p.grad is None for p in policy.parameters()))
        self.assertEqual(trainer.attempted_steps,2)

    def test_cached_nonfinite_and_optimizer_candidate_failure(self):
        policy, _, _, batch, opt, trainer = self.fixtures()
        self.assertTrue(trainer.step(batch)["updated"])
        stable = self.snapshot(policy,opt)
        corrupted = batch.reference_logprobs.clone()
        corrupted[batch.action_mask] = torch.inf
        skipped = trainer.step(replace(batch, reference_logprobs=corrupted))
        self.assertFalse(skipped["updated"])
        self.assertIn("validation",skipped["skip_reason"])
        self.assert_state_equal(stable,policy,opt)

        opt.param_groups[0]["weight_decay"] = 1e308
        stable = self.snapshot(policy,opt)
        skipped = trainer.step(batch)
        self.assertFalse(skipped["updated"], skipped)
        self.assertIn("optimizer candidate",skipped["skip_reason"])
        self.assert_state_equal(stable,policy,opt)
        self.assertEqual((trainer.attempted_steps,trainer.successful_steps),(3,1))

    def test_no_signal_still_requires_model_tokenizer_binding(self):
        policy, _, _, batch, opt, trainer = self.fixtures(mixed=False)
        before = self.snapshot(policy,opt)
        with self.assertRaises(ValueError):
            trainer.step(replace(batch,tokenizer_sha256="f"*64))
        self.assert_state_equal(before,policy,opt)

    def test_reference_and_optimizer_validation(self):
        policy, _, reference, _, optimizer, trainer = self.fixtures()
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, policy, optimizer, trainer.schedule)
        reference.requires_grad_(True)
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, reference, optimizer, trainer.schedule)
        reference.requires_grad_(False).train()
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, reference, optimizer, trainer.schedule)
        reference.eval()
        outsider = PackedDecoderLM(self.config, seed=2028)
        with self.assertRaises(ValueError):
            GRPOTrainer(policy, reference, ReferenceAdamW(outsider.parameters()), trainer.schedule)
