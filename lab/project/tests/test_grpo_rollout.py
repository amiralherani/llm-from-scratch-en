"""CH28: tests of real samples, the alignment of actions, and freezing the two snapshots."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from arabic_llm.chat_template import encode_prompt
from arabic_llm.grpo_rollout import (
    GRPOBatch, PAD, BOS, EOS, RolloutGroup, RolloutSample,
    action_logprobs, cache_rollout_logprobs, collect_rollout_groups,
    collate_rollout_groups, groups_from_ch27, rollout_seed,
    validate_rollout_batch, validate_grpo_batch,
)
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.rlvr_data import RLVRRecord, read_rlvr_jsonl
from arabic_llm.rlvr_reward import ArithmeticSpec, score_completion
from arabic_llm.tokenizer import ByteBPETokenizer


ROOT = Path(__file__).resolve().parents[1]


class GRPORolloutTests(TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tokenizer.json"
        # an intentional merge to watch the difference between the raw IDs and re-encoding.
        self.tokenizer = ByteBPETokenizer().fit([" 7", " 7"], vocab_size=260)
        self.tokenizer.save(self.path)
        self.cfg = ModelConfig(profile="grpo_rollout_test", vocab_size=self.tokenizer.vocab_size,
                               context_length=128, d_model=8, n_layers=1, n_q_heads=2,
                               n_kv_heads=1, head_dim=4, ffn_hidden_dim=16,
                               binding_mode="frozen",
                               tokenizer_sha256=sha256(self.path.read_bytes()).hexdigest())
        self.model = PackedDecoderLM(self.cfg, seed=99)
        self.records = tuple(RLVRRecord("test-fixture-" + lg, "test-fixture", lg,
                                        ArithmeticSpec("add", (3, 4)), "fixture", "teaching")
                             for lg in ("ar", "en"))

    def sample_group(self, rec, ids_and_stop, *, budget=4, context=None):
        context = self.cfg.context_length if context is None else context
        prompt = encode_prompt(self.tokenizer, rec.messages, max_tokens=context).ids
        samples = tuple(RolloutSample(ids, rollout_seed(42, 0, rec.id, i), stop,
                                      score_completion(self.tokenizer, ids, rec.spec, stop_reason=stop))
                        for i, (ids, stop) in enumerate(ids_and_stop))
        return RolloutGroup(rec.id, prompt, samples)

    def fixture(self):
        patterns = [((32, 55, EOS), "eos"),  # the same merged text, but different IDs
                    ((EOS,), "eos"),
                    ((255, EOS), "eos"),     # invalid UTF-8 with a real EOS
                    ((55, 32, 32, 32), "max_new_tokens")]  # no manufactured EOS
        groups = tuple(self.sample_group(rec, patterns) for rec in self.records)
        return groups, collate_rollout_groups(groups, self.records, self.tokenizer,
                                              max_context=self.cfg.context_length, max_new_tokens=4)

    def test_real_group_sampling_and_autoregressive_teacher_force_parity(self):
        rng = torch.random.get_rng_state().clone()
        self.model.train()
        self.model.blocks[0].eval()
        modes = [m.training for m in self.model.modules()]
        def collect(recs, round_index=0):
            return collect_rollout_groups(self.model, self.tokenizer, recs,
                                          tokenizer_path=self.path, seed=778,
                                          round_index=round_index, max_new_tokens=3)
        groups = collect(self.records)
        self.assertEqual(groups, collect(self.records))
        self.assertEqual(groups, tuple(reversed(collect(tuple(reversed(self.records))))))
        different_round = collect(self.records, 1)
        self.assertNotEqual([s.seed for g in groups for s in g.samples],
                            [s.seed for g in different_round for s in g.samples])
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual([m.training for m in self.model.modules()], modes)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        batch = collate_rollout_groups(groups, self.records, self.tokenizer,
                                       max_context=self.cfg.context_length, max_new_tokens=3)
        self.assertEqual(batch.rewards.shape, (2, 4))
        self.model.eval()
        actual = action_logprobs(self.model, batch)
        self.assertEqual(actual.shape, batch.action_mask.shape)
        self.assertEqual(actual.dtype, torch.float64)
        self.assertTrue(torch.equal(actual[~batch.mask], torch.zeros_like(actual[~batch.mask])))
        with torch.no_grad():
            # an independent reference: we redo forward for each prefix as generate_chat does,
            # and compute log(prob) from softmax to strengthen the match of the distribution.
            for bi, group in enumerate(groups):
                for gi, sample in enumerate(group.samples):
                    prefix = list(group.prompt_ids)
                    for j, token in enumerate(sample.generated_ids):
                        x = torch.tensor([prefix], dtype=torch.long)
                        logits = self.model(x, segment_ids=torch.zeros_like(x),
                                            position_ids=torch.arange(len(prefix))[None],
                                            valid_mask=torch.ones_like(x, dtype=torch.bool))
                        z = logits[0, -1].double().clone()
                        z[[PAD, BOS]] = -torch.inf
                        expected = torch.softmax(z - z.max(), dim=-1)[token].log()
                        torch.testing.assert_close(actual[bi, gi, j], expected,
                                                   atol=2e-6, rtol=0)
                        prefix.append(token)

    def test_raw_ids_alignment_and_eos_without_retokens(self):
        groups, batch = self.fixture()
        self.assertEqual(self.tokenizer.encode(" 7"), [259])
        self.assertEqual(groups[0].samples[0].generated_ids, (32, 55, EOS))
        self.assertEqual(tuple(batch.action_ids[0, 0, batch.mask[0, 0]].tolist()),
                         (32, 55, EOS))
        self.assertEqual(batch.rewards.tolist(), [[1., 0., 0., 0.], [1., 0., 0., 0.]])
        self.assertEqual(tuple(batch.action_mask.sum(dim=-1)[0].tolist()), (3, 1, 2, 4))
        for bi, group in enumerate(groups):
            self.assertGreater(group.prompt_ids.count(EOS), 0)
            p = len(group.prompt_ids)
            for gi, s in enumerate(group.samples):
                n = len(s.generated_ids)
                self.assertEqual(batch.input_ids[bi, gi, batch.valid_mask[bi, gi]].tolist(),
                                 list(group.prompt_ids + s.generated_ids[:-1]))
                self.assertEqual(batch.action_positions[bi, gi, batch.mask[bi, gi]].tolist(),
                                 list(range(p - 1, p + n - 1)))
                self.assertEqual(batch.action_ids[bi, gi, batch.mask[bi, gi]].tolist(),
                                 list(s.generated_ids))
                self.assertTrue((batch.input_ids[bi, gi, ~batch.valid_mask[bi, gi]] == PAD).all())
        # the padding carries EOS formally only, not a real reward/target.
        self.assertFalse(batch.mask[0, 1, 1:].any())
        self.assertFalse((batch.action_ids[0, 3, batch.mask[0, 3]] == EOS).any())
        validate_rollout_batch(batch)

    def test_generation_actual_context_limit_and_eos_priority(self):
        record = self.records[1]
        p = len(encode_prompt(self.tokenizer, record.messages, max_tokens=128).ids)
        self.model = PackedDecoderLM(replace(self.cfg, context_length=p+1))
        def choose(token):
            def forward(x, **kwargs):
                logits = torch.zeros((*x.shape, self.cfg.vocab_size))
                logits[..., token] = 1e4
                return logits
            return forward
        with mock.patch.object(self.model, "forward", side_effect=choose(55)):
            groups = collect_rollout_groups(self.model, self.tokenizer, (record,),
                                            tokenizer_path=self.path, max_new_tokens=4)
        self.assertTrue(all(s.generated_ids == (55,) and s.stop_reason == "context_limit"
                            and s.reward.reason == "incomplete" for s in groups[0].samples))
        batch = collate_rollout_groups(groups, (record,), self.tokenizer,
                                       max_context=p+1, max_new_tokens=4)
        self.assertTrue(batch.mask.all())
        self.assertTrue((batch.action_ids == 55).all())
        with mock.patch.object(self.model, "forward", side_effect=choose(EOS)):
            groups = collect_rollout_groups(self.model, self.tokenizer, (record,),
                                            tokenizer_path=self.path, max_new_tokens=4)
        self.assertTrue(all(s.generated_ids == (EOS,) and s.stop_reason == "eos"
                            for s in groups[0].samples))

    def test_frozen_independent_cache_and_grad(self):
        _, batch = self.fixture()
        old = deepcopy(self.model).eval().requires_grad_(False)
        ref = deepcopy(self.model).eval().requires_grad_(False)
        before = [p.detach().clone() for m in (old, ref) for p in m.parameters()]
        cached = cache_rollout_logprobs(batch, old, ref)
        self.assertIsInstance(cached, GRPOBatch)
        validate_grpo_batch(cached)
        self.assertTrue(torch.equal(cached.old_logprobs, cached.reference_logprobs))
        current = action_logprobs(self.model, cached)
        self.assertTrue(current.requires_grad)
        torch.testing.assert_close(current, cached.old_logprobs, atol=0, rtol=0)
        (-current[batch.mask].mean()).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.model.parameters()))
        self.assertTrue(all(p.grad is None and not p.requires_grad
                            for m in (old, ref) for p in m.parameters()))
        after = [p for m in (old, ref) for p in m.parameters()]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after)))
        self.assertFalse(cached.reference_logprobs.requires_grad)
        with self.assertRaisesRegex(ValueError, "independent"):
            cache_rollout_logprobs(batch, old, old)
        with self.assertRaisesRegex(ValueError, "frozen"):
            cache_rollout_logprobs(batch, self.model, ref)
        cached.old_logprobs[~cached.mask] = -1.
        with self.assertRaisesRegex(ValueError, "old_logprobs"):
            validate_grpo_batch(cached)

    def test_malformed_tampered_ids_reward_and_masks_rejected(self):
        groups, batch = self.fixture()
        g = groups[0]
        s = g.samples[0]
        def bad_group(s):
            return replace(g, samples=(s,) + g.samples[1:])
        def collate(gr):
            return collate_rollout_groups((gr, groups[1]), self.records, self.tokenizer,
                                          max_context=128, max_new_tokens=4)
        cases = [
            replace(g, prompt_ids=g.prompt_ids[:-1] + (1,)),
            bad_group(replace(s, generated_ids=(True, EOS))),
            bad_group(replace(s, generated_ids=(PAD, EOS))),
            bad_group(replace(s, generated_ids=(EOS, 55, EOS))),
            bad_group(replace(s, generated_ids=(55,), stop_reason="max_new_tokens")),
            bad_group(replace(s, generated_ids=(55,), stop_reason="context_limit")),
            bad_group(replace(s, generated_ids=(55,), stop_reason="eos")),
            bad_group(replace(s, generated_ids=())),
            bad_group(replace(s, reward=replace(s.reward, reward=0))),
            bad_group(replace(s, reward=replace(s.reward, reward=True))),
            bad_group(replace(s, seed=g.samples[1].seed)),
        ]
        for group in cases:
            with self.subTest(group=group):
                with self.assertRaises((ValueError, TypeError)):
                    collate(group)
        mask = batch.action_mask.clone()
        mask[0, 1, 1] = True
        with self.assertRaisesRegex(ValueError, "action_mask"):
            action_logprobs(self.model, replace(batch, action_mask=mask))
        wrong_positions = batch.action_positions.clone()
        wrong_positions[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "action_positions"):
            action_logprobs(self.model, replace(batch, action_positions=wrong_positions))
        with self.assertRaisesRegex(ValueError, "tokenizer/context"):
            action_logprobs(self.model, replace(batch, tokenizer_sha256="0" * 64))

    def test_nonfinite_action_logits_are_numerical_failure_not_shape_error(self):
        _, batch = self.fixture()
        b, g, t = batch.input_ids.shape
        logits = torch.zeros((b*g, t, self.cfg.vocab_size))
        logits[0,0,0] = torch.nan
        with mock.patch.object(self.model, "forward", return_value=logits):
            with self.assertRaisesRegex(FloatingPointError, "nonfinite causal"):
                action_logprobs(self.model, batch)
        with mock.patch.object(self.model, "forward", return_value=logits[:, :, :-1]):
            with self.assertRaisesRegex(ValueError, "invalid causal"):
                action_logprobs(self.model, batch)

    def test_ch27_actual_train_only_source_and_tamper_controls(self):
        tokenizer = ByteBPETokenizer.load(ROOT / "artifacts/tokenizer_ch02.json")
        records = read_rlvr_jsonl(ROOT / "data/ch27/train.jsonl")
        rows = [json.loads(line) for line in
                (ROOT / "artifacts/ch27_rollouts.jsonl").read_text().splitlines()]
        groups = groups_from_ch27(rows, records, tokenizer)
        self.assertEqual(len(groups), 24)
        self.assertTrue(all(len(g.samples) == 4 for g in groups))
        batch = collate_rollout_groups(groups, records, tokenizer, max_context=128)
        self.assertEqual(batch.action_mask.shape, (24, 4, 8))
        self.assertEqual(batch.rewards.sum().item(), 0)
        self.assertEqual(batch.tokenizer_sha256,
                         sha256((ROOT / "artifacts/tokenizer_ch02.json").read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "non-train/val"):
            groups_from_ch27(rows + [{"split":"test"}], records, tokenizer)
        selected = next(i for i, r in enumerate(rows)
                        if r["split"] == "train" and r["model"] == "sft" and r["method"] == "sample")
        row = rows[selected]
        for change in [{"seed": row["seed"]+1}, {"reward": True}, {"reward": 1},
                       {"temperature": 0.8}, {"generated_ids":[True, EOS]},
                       {"prompt_ids": [BOS, 42]}, {"expected":12345}]:
            corrupt = rows[:selected] + [dict(row, **change)] + rows[selected+1:]
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                groups_from_ch27(corrupt, records, tokenizer)
        with self.assertRaisesRegex(ValueError, "missing"):
            groups_from_ch27(rows[:selected] + rows[selected+1:], records, tokenizer)
