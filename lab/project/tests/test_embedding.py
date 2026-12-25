"""CH03 tests: choosing the rows of E, the gradient, padding, and masked division."""

import unittest

import torch
from torch import nn

from arabic_llm.embedding import TokenEmbedding, masked_mean


class TokenEmbeddingTests(unittest.TestCase):
    def test_local_random_generator_and_parameter(self):
        before = torch.get_rng_state().clone()
        first = TokenEmbedding(12, 5, pad_id=3, seed=19)
        second = TokenEmbedding(12, 5, pad_id=3, seed=19)
        other_seed = TokenEmbedding(12, 5, pad_id=3, seed=20)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual(dict(first.named_parameters()).keys(), {"weight"})
        self.assertIsInstance(first.weight, nn.Parameter)
        self.assertTrue(first.weight.requires_grad)
        self.assertEqual(tuple(first.weight.shape), (12, 5))
        torch.testing.assert_close(first.weight, second.weight, rtol=0, atol=0)
        self.assertFalse(torch.equal(first.weight, other_seed.weight))
        self.assertTrue(torch.equal(first.weight[3], torch.zeros(5)))

    def test_shapes_and_explicit_lookup(self):
        layer = TokenEmbedding(12, 4)
        seq = torch.tensor([3, 0, 8], dtype=torch.long)
        batch = torch.tensor([[3, 0, 8], [5, 0, 6]], dtype=torch.long)
        out = layer(seq)
        self.assertEqual(tuple(out.shape), (3, 4))
        self.assertEqual(tuple(layer(batch).shape), (2, 3, 4))
        torch.testing.assert_close(out, torch.stack([layer.weight[i] for i in seq]), rtol=0, atol=0)
        torch.testing.assert_close(layer(batch)[0], out, rtol=0, atol=0)

    def test_reference_parity_forward_backward(self):
        pad = 3
        custom = TokenEmbedding(12, 5, pad_id=pad, seed=123, dtype=torch.float64)
        reference = nn.Embedding(12, 5, padding_idx=pad, dtype=torch.float64)
        with torch.no_grad():
            reference.weight.copy_(custom.weight)
        ids = torch.tensor([[2, 2, 4, pad], [5, 2, pad, pad]])
        coefficients = torch.arange(1, 41, dtype=torch.float64).reshape(2, 4, 5)
        actual, expected = custom(ids), reference(ids)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        (actual * coefficients).sum().backward()
        (expected * coefficients).sum().backward()
        torch.testing.assert_close(custom.weight.grad, reference.weight.grad, atol=0, rtol=0)

    def test_repeated_rows_accumulate_gradient_and_pad_zero(self):
        layer = TokenEmbedding(8, 3, pad_id=7)
        ids = torch.tensor([[1, 1, 3], [1, 7, 7]])
        layer(ids).sum().backward()
        expected = torch.zeros(8, 3)
        expected[1].fill_(3)
        expected[3].fill_(1)
        torch.testing.assert_close(layer.weight.grad, expected, rtol=0, atol=0)

    def test_pad_output_zero_after_alteration(self):
        layer = TokenEmbedding(12, 4, pad_id=3)
        with torch.no_grad():
            # NaN in the outer PAD row shows why multiplying it by zero is not enough.
            layer.weight[3].fill_(float("nan"))
        out = layer(torch.tensor([3, 5, 3]))
        torch.testing.assert_close(out[[0, 2]], torch.zeros(2, 4), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        torch.testing.assert_close(layer.weight.grad[3], torch.zeros(4), rtol=0, atol=0)
        parameter = layer.weight
        self.assertIs(layer.zero_pad_row_(), layer)
        self.assertIs(layer.weight, parameter)
        self.assertTrue(torch.equal(layer.weight[3], torch.zeros(4)))

    def test_optimizer_probe_and_explicit_projection(self):
        layer = TokenEmbedding(10, 6, pad_id=9)
        opt = torch.optim.SGD(layer.parameters(), lr=0.1, weight_decay=0.1)
        before = layer.weight.detach().clone()
        ids = torch.tensor([[0, 1, 9]])
        target = torch.ones(1, 3, 6)
        loss = (layer(ids) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(layer.weight[0], before[0]))
        # specific to this update starting from the zero row; the masking, not this optimizer, is the contract.
        self.assertTrue(torch.equal(layer.weight[9], torch.zeros(6)))
        with torch.no_grad():
            layer.weight[9].fill_(5)
        layer.zero_pad_row_()
        self.assertTrue(torch.equal(layer.weight[9], torch.zeros(6)))

    def test_invalid_ids_rejected(self):
        layer = TokenEmbedding(8, 3)
        for ids in (
            torch.tensor([0.0]), torch.tensor([False]), torch.tensor([3], dtype=torch.int32)
        ):
            with self.subTest(dtype=ids.dtype), self.assertRaises(TypeError):
                layer(ids)
        with self.assertRaises(TypeError):
            layer([1, 2])
        for ids in (
            torch.tensor(0), torch.zeros((1, 1, 1), dtype=torch.long),
            torch.empty((0, 3), dtype=torch.long), torch.tensor([], dtype=torch.long),
            torch.tensor([-1]), torch.tensor([8]),
            torch.sparse_coo_tensor([[0]], [1], (2,), dtype=torch.long),
        ):
            with self.subTest(shape=ids.shape, layout=ids.layout), self.assertRaises(ValueError):
                layer(ids)
        with self.assertRaisesRegex(ValueError, "same device"):
            layer(torch.empty((2,), dtype=torch.long, device="meta"))

    def test_invalid_constructor_rejected(self):
        invalid = [
            dict(vocab_size=0), dict(vocab_size=True), dict(embedding_dim=0),
            dict(pad_id=-1), dict(pad_id=12), dict(pad_id=True), dict(seed=-1),
            dict(seed=2**63), dict(seed=True), dict(init_std=float("nan")),
            dict(init_std=float("inf")), dict(init_std=0), dict(init_std="0.1"),
            dict(dtype=torch.long), dict(device="meta"),
        ]
        for kw in invalid:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                TokenEmbedding(**({"vocab_size": 12, "embedding_dim": 3} | kw))

    def test_output_dtype_matches_weight(self):
        ids = torch.tensor([1, 2])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                layer = TokenEmbedding(12, 4, dtype=dtype)
                self.assertEqual(layer(ids).dtype, dtype)


class MaskedMeanTests(unittest.TestCase):
    def test_mean_and_gradient(self):
        x = torch.tensor([[[2.0, 4.0], [6.0, 8.0], [999.0, 999.0]],
                          [[3.0, 9.0], [999.0, 999.0], [999.0, 999.0]]],
                         requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        out = masked_mean(x, mask)
        torch.testing.assert_close(out, torch.tensor([[4.0, 6.0], [3.0, 9.0]]), rtol=0, atol=0)
        out.sum().backward()
        expected = torch.tensor([[[0.5, 0.5], [0.5, 0.5], [0.0, 0.0]],
                                 [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]])
        torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)

    def test_masked_nan_and_dtype(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[[2.0], [float("nan")], [4.0]]], dtype=dtype, requires_grad=True)
                result = masked_mean(x, torch.tensor([[True, False, True]]))
                self.assertEqual(result.dtype, dtype)
                torch.testing.assert_close(result, torch.tensor([[3.0]], dtype=dtype), rtol=0, atol=0)
                result.sum().backward()
                torch.testing.assert_close(
                    x.grad, torch.tensor([[[0.5], [0.0], [0.5]]], dtype=dtype),
                    rtol=0, atol=0,
                )

    def test_invalid_mask_or_shape(self):
        x = torch.zeros((2, 3, 4))
        for mask in (torch.ones((2, 3)), torch.ones((2, 3), dtype=torch.long)):
            with self.assertRaises(TypeError):
                masked_mean(x, mask)
        with self.assertRaises(TypeError):
            masked_mean(torch.zeros((2, 3, 4), dtype=torch.long), torch.ones((2, 3), dtype=torch.bool))
        for mask in (
            torch.ones((2, 3, 1), dtype=torch.bool), torch.ones((2, 2), dtype=torch.bool),
            torch.tensor([[True, True, False], [False, False, False]]),
        ):
            with self.assertRaises(ValueError):
                masked_mean(x, mask)
        with self.assertRaises(ValueError):
            masked_mean(x, torch.empty((2, 3), device="meta", dtype=torch.bool))
        with self.assertRaises(ValueError):
            masked_mean(torch.zeros((2, 3, 0)), torch.ones((2, 3), dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
