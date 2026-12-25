"""CH10: tests of assembling the full model without a single optimization step."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import io
import unittest

import torch
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM, DecoderBlock


class ClassicalConfigTests(unittest.TestCase):
    def test_default_budget(self):
        c = ClassicalConfig()
        m = ClassicalDecoderLM(c)
        self.assertEqual(c.expected_parameter_count, 206080)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 206080)

    def test_custom_budget(self):
        c = ClassicalConfig(11, 9, 6, 3, 20, 3, 0)
        m = ClassicalDecoderLM(c)
        self.assertEqual(c.expected_parameter_count, sum(p.numel() for p in m.parameters()))
        self.assertEqual(len(m.blocks), 3)

    def test_frozen_config(self):
        with self.assertRaises(FrozenInstanceError):
            ClassicalConfig().num_layers = 5

    def test_invalid_sizes(self):
        for name in ("vocab_size", "max_context", "embedding_dim",
                     "num_heads", "hidden_dim", "num_layers"):
            for value in (0, -1, True, 1.5, "1"):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        replace(ClassicalConfig(), **{name: value})

    def test_head_divisibility(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            replace(ClassicalConfig(), num_heads=3)

    def test_invalid_pad(self):
        for value in (-1, 768, False, 1.5, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(ClassicalConfig(), pad_id=value)

    def test_invalid_constructor(self):
        c = ClassicalConfig()
        with self.assertRaises(TypeError):
            ClassicalDecoderLM({})
        for kw in ({"seed": -1}, {"seed": 2**63}, {"seed": False},
                   {"dtype": torch.int64}, {"device": "meta"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ClassicalDecoderLM(c, **kw)


class ClassicalDecoderTests(unittest.TestCase):
    def setUp(self):
        self.config = ClassicalConfig(17, 8, 8, 2, 16, 2, 0)
        self.model = ClassicalDecoderLM(self.config, dtype=torch.float64)
        self.ids = torch.tensor([[1, 2, 3, 4, 0], [0, 5, 0, 6, 7]], dtype=torch.long)
        self.mask = self.ids.ne(0)

    def test_shape_and_dtype(self):
        z = self.model(self.ids)
        self.assertEqual(z.shape, (2, 5, 17))
        self.assertEqual(z.dtype, torch.float64)
        self.assertEqual(z.device, self.ids.device)
        self.assertTrue(torch.isfinite(z).all().item())

    def test_no_probability_conversion(self):
        z = self.model(self.ids)[self.mask]
        self.assertTrue((z < 0).any().item())
        self.assertTrue((z > 0).any().item())
        self.assertTrue((z.sum(-1) - 1).abs().max().item() > 0.1)

    def test_explicit_mask_equals_inferred(self):
        torch.testing.assert_close(self.model(self.ids), self.model(self.ids, valid_mask=self.mask),
                                   rtol=0, atol=0)

    def test_padding_is_zero_after_each_block(self):
        outputs = []
        hooks = [block.register_forward_hook(lambda _m, _a, y: outputs.append(y))
                 for block in self.model.blocks]
        try:
            logits = self.model(self.ids)
            self.assertEqual(len(outputs), 2)
            for x in [*outputs, logits]:
                self.assertEqual(torch.count_nonzero(x[~self.mask]).item(), 0)
        finally:
            for hook in hooks:
                hook.remove()

    def test_nonzero_padding_weights_and_biases_cannot_revive_pad(self):
        with torch.no_grad():
            baseline = self.model(self.ids)
            self.model.token_embedding.weight[0].fill_(123)
            self.assertTrue(torch.equal(baseline, self.model(self.ids)))
            for block in self.model.blocks:
                block.norm1.bias.fill_(2)
                block.norm2.bias.fill_(-1)
                block.ffn.down_bias.fill_(3)
            self.model.final_norm.bias.fill_(10)
            result = self.model(self.ids)
        self.assertEqual(torch.count_nonzero(result[~self.mask]).item(), 0)
        self.assertTrue(torch.isfinite(result).all().item())

    def test_all_pad_forward_backward(self):
        all_pad = torch.zeros((2, 4), dtype=torch.long)
        z = self.model(all_pad)
        self.assertEqual(torch.count_nonzero(z).item(), 0)
        z.sum().backward()
        for p in self.model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertEqual(torch.count_nonzero(p.grad).item(), 0)

    def test_mixed_all_pad_row(self):
        x = self.ids.clone()
        x[1].zero_()
        z = self.model(x)
        self.assertEqual(torch.count_nonzero(z[1]).item(), 0)
        torch.testing.assert_close(z[0], self.model(self.ids)[0], rtol=0, atol=0)

    def test_right_padding_invariance(self):
        padded = self.model(torch.tensor([[1, 2, 3, 0, 0, 0]]))
        unpadded = self.model(torch.tensor([[1, 2, 3]]))
        torch.testing.assert_close(padded[:, :3], unpadded, rtol=1e-11, atol=1e-12)

    def test_future_mutation(self):
        mutated = self.ids.clone()
        mutated[0, 3] = 16
        original, changed = self.model(self.ids), self.model(mutated)
        torch.testing.assert_close(original[0, :3], changed[0, :3], rtol=0, atol=0)
        self.assertGreater((original[0, 3] - changed[0, 3]).abs().max().item(), 1e-6)
        torch.testing.assert_close(original[1], changed[1], rtol=0, atol=0)

    def test_prefix_truncation(self):
        torch.testing.assert_close(self.model(self.ids[:, :3]), self.model(self.ids)[:, :3],
                                   rtol=1e-11, atol=1e-12)

    def test_batch_isolation(self):
        mutated = self.ids.clone()
        mutated[1, 1] = 11
        torch.testing.assert_close(self.model(self.ids)[0], self.model(mutated)[0], rtol=0, atol=0)
        torch.testing.assert_close(self.model(self.ids)[0], self.model(self.ids[[0]])[0],
                                   rtol=1e-11, atol=1e-12)

    def test_physical_position_affects_logits(self):
        ids = torch.tensor([[1, 1, 1]])
        baseline = self.model(ids)
        with torch.no_grad():
            self.model.position_weight[1, 0].add_(0.5)
        changed = self.model(ids)
        self.assertTrue(torch.equal(baseline[:, :1], changed[:, :1]))
        self.assertGreater((baseline[:, 1] - changed[:, 1]).abs().max().item(), 1e-6)

    def test_no_future_gradient(self):
        ids = torch.tensor([[1, 2, 3, 4]])
        self.model(ids)[0, :2].square().sum().backward()
        emb = self.model.token_embedding.weight.grad
        self.assertGreater(torch.count_nonzero(emb[1:3]).item(), 0)
        self.assertEqual(torch.count_nonzero(emb[3:]).item(), 0)
        self.assertEqual(torch.count_nonzero(self.model.position_weight.grad[2:]).item(), 0)

    def test_all_parameter_gradients_finite(self):
        self.model(self.ids).square().sum().backward()
        for name, p in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())
                self.assertGreater(torch.count_nonzero(p.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(self.model.token_embedding.weight.grad[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(self.model.position_weight.grad[5:]).item(), 0)

    def test_head_is_not_tied(self):
        self.assertNotEqual(self.model.lm_head_weight.data_ptr(),
                            self.model.token_embedding.weight.data_ptr())
        self.assertFalse(torch.equal(self.model.lm_head_weight, self.model.token_embedding.weight))

    def test_layers_have_independent_weights(self):
        q0 = self.model.blocks[0].attention.qkv.q_weight
        q1 = self.model.blocks[1].attention.qkv.q_weight
        self.assertNotEqual(q0.data_ptr(), q1.data_ptr())
        self.assertFalse(torch.equal(q0, q1))

    def test_local_seed_reproducibility(self):
        same = ClassicalDecoderLM(self.config, dtype=torch.float64)
        other = ClassicalDecoderLM(self.config, dtype=torch.float64, seed=2027)
        self.assertTrue(torch.equal(same(self.ids), self.model(self.ids)))
        self.assertFalse(torch.equal(other(self.ids), self.model(self.ids)))
        for a, b in zip(same.parameters(), self.model.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_seed_wraparound_and_global_rng(self):
        state = torch.random.get_rng_state().clone()
        model = ClassicalDecoderLM(self.config, seed=2**63 - 1)
        model(self.ids)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_serialize_state_dict(self):
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        rebuilt = ClassicalDecoderLM(self.config, seed=9, dtype=torch.float64)
        rebuilt.load_state_dict(torch.load(buffer, weights_only=True))
        self.assertTrue(torch.equal(self.model(self.ids), rebuilt(self.ids)))

    def test_train_eval_equivalence_no_dropout(self):
        self.model.train()
        a = self.model(self.ids)
        self.model.eval()
        b = self.model(self.ids)
        self.assertTrue(torch.equal(a, b))

    def test_float32(self):
        model = ClassicalDecoderLM(self.config)
        self.assertEqual(model(self.ids).dtype, torch.float32)

    def test_low_precision_forward(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = ClassicalDecoderLM(self.config, dtype=dtype)
                y = model(self.ids)
                self.assertEqual(y.dtype, dtype)
                self.assertTrue(torch.isfinite(y).all().item())
                self.assertEqual(torch.count_nonzero(y[~self.mask]).item(), 0)

    def test_external_autocast_keeps_explicit_dtype(self):
        model = ClassicalDecoderLM(self.config)
        baseline = model(self.ids)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = model(self.ids)
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue(torch.equal(y, baseline))

    def test_single_token_and_context_limit(self):
        self.assertEqual(self.model(torch.tensor([[1]])).shape, (1, 1, 17))
        self.assertEqual(self.model(torch.ones((1, 8), dtype=torch.long)).shape, (1, 8, 17))
        with self.assertRaisesRegex(ValueError, "max_context"):
            self.model(torch.ones((1, 9), dtype=torch.long))

    def test_bad_input_type_and_rank(self):
        for bad in ([1, 2], torch.ones((2, 3)), torch.ones((2, 3), dtype=torch.int32)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.model(bad)
        for shape in ((3,), (1, 1, 1), (0, 3), (2, 0), ()):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.model(torch.ones(shape, dtype=torch.long))

    def test_bad_ids(self):
        for token in (-1, 17):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "out of range"):
                self.model(torch.tensor([[1, token]]))

    def test_bad_mask_dtype_and_shape(self):
        for mask in (self.mask.long(), self.mask.tolist()):
            with self.subTest(mask=mask), self.assertRaises(TypeError):
                self.model(self.ids, valid_mask=mask)
        with self.assertRaises(ValueError):
            self.model(self.ids, valid_mask=self.mask[:, :3])

    def test_inconsistent_pad_mask(self):
        for index in ((0, 0), (0, 4)):
            wrong = self.mask.clone()
            wrong[index] = ~wrong[index]
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "valid_mask must equal"):
                self.model(self.ids, valid_mask=wrong)

    def test_nonfinite_position_rejected(self):
        with torch.no_grad():
            self.model.position_weight[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "position_weight"):
            self.model(self.ids)

    def test_nonfinite_head_rejected(self):
        with torch.no_grad():
            self.model.lm_head_weight[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "lm_head_weight"):
            self.model(self.ids)


class DecoderBlockTests(unittest.TestCase):
    def test_identity_residuals_when_branches_zero(self):
        block = DecoderBlock(4, 2, 8, dtype=torch.float64)
        with torch.no_grad():
            block.attention.out_weight.zero_()
            block.ffn.down_weight.zero_()
            block.ffn.down_bias.zero_()
        x = torch.tensor([[[1., 2., 3., 4.], [3., 1., 2., 7.]]],
                         dtype=torch.float64, requires_grad=True)
        y = block(x)
        torch.testing.assert_close(y, x, rtol=0, atol=0)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)

    def test_masked_identity_residual(self):
        block = DecoderBlock(4, 2, 8, dtype=torch.float64)
        with torch.no_grad():
            block.attention.out_weight.zero_()
            block.ffn.down_weight.zero_()
            block.ffn.down_bias.zero_()
        x = torch.ones((1, 2, 4), dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[True, False]])
        y = block(x, valid_mask=mask)
        self.assertTrue(torch.equal(y, x.masked_fill(~mask[..., None], 0)))
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad, y))

    def test_wrong_width_and_bad_input(self):
        block = DecoderBlock(4, 2, 8)
        with self.assertRaises(ValueError):
            block(torch.zeros((1, 2, 3)))
        with self.assertRaises(ValueError):
            block(torch.full((1, 2, 4), float("nan")))


if __name__ == "__main__":
    unittest.main()
