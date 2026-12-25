"""Tests of CH11 decoding: stopping, randomness and the use of the prefix."""
import unittest
from unittest.mock import patch

import torch

from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_generation import generate_ids


class ClassicalGenerationTests(unittest.TestCase):
    def setUp(self):
        cfg = ClassicalConfig(vocab_size=12, max_context=8, embedding_dim=8,
                              num_heads=2, hidden_dim=16, num_layers=2, pad_id=9)
        self.model = ClassicalDecoderLM(cfg)
        self.args = dict(bos_id=10, eos_id=11, max_new_tokens=4)

    def gen(self, prompt=(10, 1), **kwargs):
        args = self.args | kwargs
        return generate_ids(self.model, prompt, **args)

    def test_real_model_seed_replay(self):
        rng = torch.get_rng_state().clone()
        a = self.gen(seed=37, top_k=4)
        b = self.gen(seed=37, top_k=4)
        self.assertEqual(a, b)
        self.assertEqual(a[:2], [10, 1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(self.model.training)
        self.assertFalse(any(p.grad is not None for p in self.model.parameters()))

    def test_uses_full_growing_prefix_and_no_pad_bos(self):
        seen = []
        def forward(ids):
            seen.append(ids.tolist()[0])
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(self.model.training)
            scores = torch.zeros((1, ids.shape[1], 12))
            scores[0, -1, 9] = 20   # PAD forbidden
            scores[0, -1, 10] = 19  # BOS forbidden
            scores[0, -1, 3] = 10
            return scores
        with patch.object(self.model, "forward", side_effect=forward):
            out = self.gen(greedy=True)
        self.assertEqual(out, [10, 1, 3, 3, 3, 3])
        self.assertEqual(seen, [[10, 1], [10, 1, 3], [10, 1, 3, 3], [10, 1, 3, 3, 3]])

    def test_greedy_tie_lowest(self):
        with patch.object(self.model, "forward", side_effect=lambda ids:
                          torch.zeros(1, ids.shape[1], 12)):
            self.assertEqual(self.gen(greedy=True), [10, 1, 0, 0, 0, 0])
            self.assertEqual(self.gen(top_k=1), [10, 1, 0, 0, 0, 0])

    def test_top_k_never_samples_excluded_tokens(self):
        def forward(ids):
            x = torch.arange(12, dtype=torch.float32).expand(1, ids.shape[1], -1).clone()
            x[..., 11] = -50
            return x
        with patch.object(self.model, "forward", side_effect=forward):
            for seed in range(5):
                out = self.gen(seed=seed, top_k=2)
                self.assertTrue(set(out[2:]) <= {7, 8})

    def test_eos_stops_once_and_is_included(self):
        def forward(ids):
            scores = torch.zeros((1, ids.shape[1], 12))
            scores[..., 11] = 9
            return scores
        with patch.object(self.model, "forward", side_effect=forward) as called:
            self.assertEqual(self.gen(greedy=True), [10, 1, 11])
            self.assertEqual(called.call_count, 1)

    def test_existing_terminal_eos_stops_without_forward(self):
        with patch.object(self.model, "forward") as called:
            self.assertEqual(self.gen([10, 1, 11]), [10, 1, 11])
            called.assert_not_called()

    def test_context_limit_no_truncation(self):
        with patch.object(self.model, "forward", side_effect=lambda ids:
                          torch.zeros(1, ids.shape[1], 12)) as called:
            out = self.gen([10, 1, 2, 3, 4, 5, 6], max_new_tokens=100, greedy=True)
            self.assertEqual(out, [10, 1, 2, 3, 4, 5, 6, 0])
            self.assertEqual(called.call_count, 1)

    def test_full_context_and_zero_generation(self):
        with patch.object(self.model, "forward") as called:
            self.assertEqual(self.gen([0]*8), [0]*8)
            prompt = [10, 1]
            result = self.gen(prompt, max_new_tokens=0)
            self.assertEqual(result, prompt)
            self.assertIsNot(result, prompt)
            called.assert_not_called()

    def test_no_prompt_mutation(self):
        prompt = [10, 1]
        self.gen(prompt)
        self.assertEqual(prompt, [10, 1])

    def test_invalid_prompts(self):
        for prompt in ([], [0]*9, [9], [1,10], [11,1], [1,12], [True], [-1]):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.gen(prompt)

    def test_invalid_temperature(self):
        for val in (0, -1, float("inf"), float("nan")):
            with self.subTest(val=val), self.assertRaises(ValueError):
                self.gen(temperature=val)
        with self.assertRaises(TypeError):
            self.gen(temperature=True)

    def test_extreme_temperature_stable(self):
        with patch.object(self.model, "forward", side_effect=lambda ids:
                          torch.zeros(1, ids.shape[1], 12)):
            out = self.gen(temperature=1e-300)
            self.assertEqual(out[:2], [10, 1])
            self.assertTrue(all(x not in (9, 10) for x in out[2:]))

    def test_invalid_seed_count_top_k_and_specials(self):
        cases = [dict(seed=-1), dict(seed=2**63), dict(seed=True),
                 dict(max_new_tokens=-1), dict(max_new_tokens=True),
                 dict(top_k=0), dict(top_k=11), dict(top_k=True),
                 dict(bos_id=9), dict(eos_id=10), dict(eos_id=12)]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.gen(**args)
        with self.assertRaises(TypeError):
            self.gen(greedy=1)

    def test_eval_mode_and_existing_gradients_unchanged(self):
        self.model.eval()
        self.model(torch.tensor([[10, 1]])).sum().backward()
        before = [p.grad.clone() for p in self.model.parameters()]
        self.gen()
        self.assertFalse(self.model.training)
        for p, g in zip(self.model.parameters(), before):
            self.assertTrue(torch.equal(p.grad, g))

    def test_restore_mixed_mode_on_failure(self):
        self.model.train()
        self.model.blocks[0].eval()
        before = [m.training for m in self.model.modules()]
        with patch.object(self.model, "forward", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                self.gen()
        self.assertEqual([m.training for m in self.model.modules()], before)

    def test_reject_nonfinite_logits(self):
        with patch.object(self.model, "forward", side_effect=lambda ids:
                          torch.full((1, ids.shape[1], 12), float("nan"))):
            with self.assertRaisesRegex(ValueError, "finite"):
                self.gen()


if __name__ == "__main__":
    unittest.main()
