"""CH32: a test of real storage/numeric quantization against a standard Python reference."""
from dataclasses import replace
import math
import random
import struct
import unittest

import torch

from arabic_llm.weight_quantization import (
    QuantizedMatrix,
    quantize_matrix,
    dequantize_matrix,
    validate_quantized_matrix,
)


def f32(x):
    """An independent rounding to IEEE FP32 through struct, not torch.round."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def ceil_scale(m, qmax):
    if m == 0:
        return 1.0
    val = f32(max(m / qmax, 2.0 ** -149))
    if val * qmax < m:
        raw = struct.unpack("<I", struct.pack("<f", val))[0] + 1
        val = struct.unpack("<f", struct.pack("<I", raw))[0]
    return val


def scalar_reference(weights, bits, group_size):
    """An element-by-element reference: Python's round() + pack/unpack for an FP32 scale."""
    qmax = 2 ** (bits - 1) - 1
    rows, cols = len(weights), len(weights[0])
    count = math.ceil(cols / group_size)
    result_codes, result_scales, result_values = [], [], []
    ceiling = f32(float.fromhex("0x1.fffffep127"))
    for row in weights:
        row_codes, row_scales, row_values = [], [], []
        for idx in range(count):
            chunk = row[idx * group_size : (idx + 1) * group_size]
            chunk = chunk + [0.0] * (group_size - len(chunk))
            scale = ceil_scale(max(map(abs, chunk)), qmax)
            signed = [max(-qmax, min(qmax, round(value / scale))) for value in chunk]
            codes = [value + qmax for value in signed]
            if bits == 4:
                codes = [codes[j] + 16 * codes[j + 1] for j in range(0, len(codes), 2)]
            row_codes.append(codes)
            row_scales.append(scale)
            row_values += [f32(max(-ceiling, min(ceiling, value * scale))) for value in signed]
        result_codes.append(row_codes)
        result_scales.append(row_scales)
        result_values.append(row_values[:cols])
    assert rows == len(result_values)
    return result_codes, result_scales, result_values


class WeightQuantizationTests(unittest.TestCase):
    def setUp(self):
        self.w = torch.tensor([[1., -3., 2., .1, 0.],
                               [.5, 1., -2., 4., 0.]], dtype=torch.float32)

    def compare_scalar(self, weight, bits, gs):
        exp_c, exp_s, exp_w = scalar_reference(weight.tolist(), bits, gs)
        q = quantize_matrix(weight, bits, group_size=gs)
        self.assertEqual(q.codes.tolist(), exp_c)
        self.assertEqual(q.scales.tolist(), exp_s)
        self.assertEqual(dequantize_matrix(q).tolist(), exp_w)
        self.assertEqual(q.nbytes, q.codes.numel() + 4 * q.scales.numel())
        self.assertIsNone(validate_quantized_matrix(q))

    def test_scalar_oracle_fixed_odd_cols(self):
        for bits in (4, 8):
            self.compare_scalar(self.w, bits, 4)

    def test_scalar_oracle_random_geometry(self):
        rng = random.Random(32026)
        for bits in (4, 8):
            for rows, cols, gs in ((1, 1, 2), (2, 33, 32), (5, 7, 4), (3, 8, 6), (2, 64, 32)):
                w = torch.tensor([[rng.uniform(-10, 10) for _ in range(cols)]
                                  for _ in range(rows)], dtype=torch.float32)
                with self.subTest(bits=bits, shape=(rows, cols), gs=gs):
                    self.compare_scalar(w, bits, gs)

    def test_int4_low_nibble_earlier_and_odd_padding(self):
        q = quantize_matrix(torch.tensor([[-7., 0., 7.]]), 4, 4)
        self.assertEqual(q.codes.tolist(), [[[0x70, 0x7E]]])
        self.assertEqual(q.scales.tolist(), [[1.]])
        self.assertEqual(dequantize_matrix(q).tolist(), [[-7., 0., 7.]])
        self.assertEqual(q.nbytes, 6)  # 2 actual bytes + one FP32 scale

    def test_int8_true_byte_codes(self):
        q = quantize_matrix(torch.tensor([[-127., 0., 127.]]), 8, 4)
        self.assertEqual(q.codes.tolist(), [[[0, 127, 254, 127]]])
        self.assertEqual(q.nbytes, 8)
        self.assertEqual(dequantize_matrix(q).tolist(), [[-127., 0., 127.]])

    def test_round_half_to_even_signed(self):
        for bits in (4, 8):
            qmax = 2 ** (bits - 1) - 1
            w = torch.tensor([[qmax, .5, 1.5, 2.5, -.5, -1.5, -2.5, -qmax]])
            q = quantize_matrix(w, bits, 8)
            self.assertEqual(q.scales.tolist(), [[1.]])
            self.assertEqual(dequantize_matrix(q).tolist(), [[qmax, 0., 2., 2., 0., -2., -2., -qmax]])

    def test_default_group_size_and_real_bytes(self):
        w = torch.ones((3, 33))
        q8 = quantize_matrix(w, 8)
        q4 = quantize_matrix(w, 4)
        self.assertEqual(q8.group_size, 32)
        self.assertEqual(q8.codes.shape, (3, 2, 32))
        self.assertEqual(q4.codes.shape, (3, 2, 16))
        self.assertEqual(q8.scales.shape, (3, 2))
        self.assertEqual(q8.nbytes, 3 * 2 * (32 + 4))
        self.assertEqual(q4.nbytes, 3 * 2 * (16 + 4))

    def test_zero_group_canonical(self):
        for bits, literal in ((4, 0x77), (8, 127)):
            q = quantize_matrix(torch.zeros((2, 5)), bits, 4)
            self.assertTrue((q.codes == literal).all().item())
            self.assertTrue((q.scales == 1).all().item())
            self.assertTrue((dequantize_matrix(q) == 0).all().item())

    def test_no_crossrow_or_group_scale(self):
        w = torch.tensor([[7., -7., 70., -70.], [.7, -.7, .07, -.07]])
        q = quantize_matrix(w, 4, 2)
        self.assertEqual(q.scales.shape, (2, 2))
        self.compare_scalar(w, 4, 2)
        self.assertTrue((q.scales[:, 0] != q.scales[:, 1]).all().item())
        self.assertTrue((q.scales[0] != q.scales[1]).all().item())

    def test_maximum_f32_saturation_finite(self):
        m = torch.finfo(torch.float32).max
        w = torch.tensor([[m, -m, m / 2, -m / 2]], dtype=torch.float32)
        for bits in (4, 8):
            q = quantize_matrix(w, bits, 4)
            out = dequantize_matrix(q)
            self.assertTrue(torch.isfinite(out).all().item())
            self.assertEqual(out[0, 0].item(), m)
            self.assertEqual(out[0, 1].item(), -m)
            self.compare_scalar(w, bits, 4)

    def test_subnormal_scale_covers_source(self):
        u = 2.0 ** -149
        w = torch.tensor([[u, -u, 0., 0., 190*u, -190*u, 130*u, 0.],
                          [2*u, -2*u, 3*u, -3*u, 0., 0., 0., 0.]])
        for bits in (4, 8):
            q = quantize_matrix(w, bits, 4)
            self.assertTrue((q.scales > 0).all().item())
            m = w.reshape(2, 2, 4).double().abs().amax(-1)
            self.assertTrue((q.scales.double() * (2 ** (bits-1)-1) >= m).all().item())
            self.compare_scalar(w, bits, 4)

    def test_input_no_mutation_or_grad(self):
        w = self.w.clone().requires_grad_()
        before = w.detach().clone()
        q = quantize_matrix(w, 4, 4)
        deq = dequantize_matrix(q)
        self.assertTrue(torch.equal(w, before))
        self.assertFalse(q.scales.requires_grad)
        self.assertFalse(q.codes.requires_grad)
        self.assertFalse(deq.requires_grad)
        deq.zero_()
        self.assertTrue(torch.equal(w, before))

    def test_noncontiguous_input_supported(self):
        w = self.w.t()
        self.assertFalse(w.is_contiguous())
        for bits in (4, 8):
            self.compare_scalar(w, bits, 2)

    def test_invalid_bits_and_group_sizes(self):
        for bits in (0, 3, 16, 4.0, True, "4"):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                quantize_matrix(self.w, bits)
        for gs in (0, -2, 1, 3, 2.0, True):
            with self.subTest(group_size=gs), self.assertRaises(ValueError):
                quantize_matrix(self.w, 4, gs)

    def test_reject_nonfinite_input(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            w = self.w.clone()
            w[0, 0] = bad
            with self.assertRaises(ValueError):
                quantize_matrix(w, 8)

    def test_reject_malformed_input(self):
        with self.assertRaises(TypeError):
            quantize_matrix([[1.]], 4)
        for w in (torch.ones((0, 2)), torch.ones((2, 0)), torch.ones(4), torch.ones((2, 2, 2)),
                  self.w.double(), self.w.to(torch.int8), torch.ones((2, 2), device="meta"),
                  self.w.to_sparse()):
            with self.subTest(shape=w.shape, dtype=w.dtype), self.assertRaises(ValueError):
                quantize_matrix(w, 4)

    def test_reject_reserved_int4_low_and_high(self):
        q = quantize_matrix(self.w, 4, 4)
        for mask in (0x0F, 0xF0):
            codes = q.codes.clone()
            codes[0, 0, 0] |= mask
            with self.assertRaises(ValueError):
                dequantize_matrix(replace(q, codes=codes))

    def test_reject_reserved_int8(self):
        q = quantize_matrix(self.w, 8, 4)
        codes = q.codes.clone()
        codes[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            dequantize_matrix(replace(q, codes=codes))

    def test_reject_nonzero_padding(self):
        q4 = quantize_matrix(self.w, 4, 4)
        c4 = q4.codes.clone()
        c4[0, -1, -1] = 0x78   # low nibble at padded column != zero code 7
        with self.assertRaises(ValueError):
            validate_quantized_matrix(replace(q4, codes=c4))
        q8 = quantize_matrix(self.w, 8, 4)
        c8 = q8.codes.clone()
        c8[0, -1, -1] = 128
        with self.assertRaises(ValueError):
            validate_quantized_matrix(replace(q8, codes=c8))

    def test_reject_noncanonical_zero_group(self):
        q = quantize_matrix(torch.zeros((1, 4)), 4, 4)
        with self.assertRaises(ValueError):
            validate_quantized_matrix(replace(q, scales=torch.full_like(q.scales, 2.)))

    def test_reject_nonfinite_and_nonpositive_scales(self):
        q = quantize_matrix(self.w, 4, 4)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            scale = q.scales.clone()
            scale[0, 0] = bad
            with self.assertRaises(ValueError):
                dequantize_matrix(replace(q, scales=scale))

    def test_reject_quantized_geometry(self):
        q = quantize_matrix(self.w, 4, 4)
        for fields in ({"bits": 5}, {"cols": 0}, {"cols": True}, {"rows": 3}, {"group_size": 3},
                       {"group_size": 6}, {"codes": q.codes.float()}, {"codes": q.codes[:, :, :1]},
                       {"scales": q.scales.double()}, {"scales": q.scales[:, :1]},
                       {"codes": q.codes.to("meta")}):
            with self.subTest(fields=list(fields)), self.assertRaises(ValueError):
                validate_quantized_matrix(replace(q, **fields))
        with self.assertRaises(TypeError):
            validate_quantized_matrix(self.w)

    def test_reject_noncontiguous_payload(self):
        q = quantize_matrix(self.w, 4, 4)
        scales = q.scales.t()
        self.assertEqual(scales.shape, q.scales.shape)
        self.assertFalse(scales.is_contiguous())
        with self.assertRaises(ValueError):
            validate_quantized_matrix(replace(q, scales=scales))
        codes = q.codes.transpose(0, 1)
        self.assertEqual(codes.shape, q.codes.shape)
        self.assertFalse(codes.is_contiguous())
        with self.assertRaises(ValueError):
            validate_quantized_matrix(replace(q, codes=codes))

    def test_payload_mutation_revalidation(self):
        q = quantize_matrix(self.w, 4, 4)
        q.codes[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            dequantize_matrix(q)


if __name__ == "__main__":
    unittest.main()
