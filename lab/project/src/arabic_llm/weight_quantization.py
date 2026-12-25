"""CH32: symmetric weight quantization on groups within each row, with real INT4 packing.

The physical codes are uint8 with an encoding offset qmax (not a learned zero-point):
q_signed ∈ [-qmax,+qmax] -> code=q_signed+qmax. We leave the all-ones code
reserved. We store INT8 in one byte and INT4 in half a byte (the earlier one in the low nibble).
The scales are FP32, and the original dimensions are restored after dequantization. This is weight-only
storage compression, not a kernel for computing the dot product in integers.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

DEFAULT_GROUP_SIZE = 32
# the smallest positive FP32 on an IEEE-754 platform with denormals enabled.
_MIN_FP32 = 2.0 ** -149
_MAX_FP32 = torch.finfo(torch.float32).max


def _qmax(bits: int) -> int:
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits must be the integer 4 or 8")
    return (1 << (bits - 1)) - 1


def _geometry(rows: int, cols: int, bits: int, group_size: int) -> tuple[int, int, int]:
    limit = _qmax(bits)
    if any(type(x) is not int or x <= 0 for x in (rows, cols)):
        raise ValueError("rows and cols must be positive integers")
    if type(group_size) is not int or group_size < 2 or group_size % 2:
        raise ValueError("group_size must be a positive even integer >= 2")
    groups = (cols + group_size - 1) // group_size
    return limit, groups, groups * group_size


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """A description of the matrix and its physical payload, without an FP32 copy of the weights.

    codes: [rows, groups, group_size] (8 bit) or [..., group_size//2] (4 bit).
    scales: [rows, groups], FP32.
    rows and cols are the source dimensions; only the columns are widened, and cut back on dequantization.
    frozen prevents changing the fields, not writing inside the tensors; so we check
    the payload when it is used. nbytes is the size of the tensors, not the metadata or RSS.
    """

    rows: int
    cols: int
    bits: int
    group_size: int
    codes: torch.Tensor
    scales: torch.Tensor

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales))


def _unpack_codes(q: QuantizedMatrix) -> torch.Tensor:
    # called after checking the types and the shape. The order of the two halves is explicit and independent of endianness.
    if q.bits == 8:
        return q.codes
    lo = q.codes & 0x0F
    hi = q.codes >> 4
    return torch.stack((lo, hi), dim=-1).reshape(q.rows, q.scales.shape[1], q.group_size)


def _validate_tensor(value: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if (value.is_nested or value.layout != torch.strided or value.device.type != "cpu"
            or value.dtype != dtype or tuple(value.shape) != shape
            or not value.is_contiguous() or value.is_conj() or value.is_neg()):
        raise ValueError(f"invalid {name} shape, dtype, device, or layout")


@torch.no_grad()
def validate_quantized_matrix(q: QuantizedMatrix) -> None:
    """A strict check, even for payloads made by hand or read from a file."""
    if type(q) is not QuantizedMatrix:
        raise TypeError("expected QuantizedMatrix")
    limit, groups, padded_cols = _geometry(q.rows, q.cols, q.bits, q.group_size)
    units = q.group_size if q.bits == 8 else q.group_size // 2
    _validate_tensor(q.codes, torch.uint8, (q.rows, groups, units), "codes")
    _validate_tensor(q.scales, torch.float32, (q.rows, groups), "scales")
    if not torch.isfinite(q.scales).all().item() or (q.scales <= 0).any().item():
        raise ValueError("scales must be finite and strictly positive")
    unpacked = _unpack_codes(q)
    if (unpacked > 2 * limit).any().item():
        raise ValueError("reserved all-ones code is not allowed")
    pad = padded_cols - q.cols
    if pad and (unpacked.reshape(q.rows, padded_cols)[:, q.cols:] != limit).any().item():
        raise ValueError("padding must use the canonical zero code")
    zeros = (unpacked == limit).all(dim=-1)
    if (q.scales[zeros] != 1).any().item():
        raise ValueError("all-zero groups must use scale=1")


@torch.no_grad()
def quantize_matrix(weight: torch.Tensor, bits: int, group_size: int = DEFAULT_GROUP_SIZE) -> QuantizedMatrix:
    """W[R,C] FP32 -> QuantizedMatrix.

    We compute m=max |w| for the group in FP64. For a non-zero group s=m/qmax,
    with a floor of 2^-149; we store s in FP32, rounding up if the
    saved s does not cover m (s*qmax<m). So a small scale does not become zero,
    and the group's peak does not fall into the clamp because of rounding the scale. For a zero group
    s=1. Signed q=clip(round_even(w/s),-qmax,qmax) in FP64.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a Tensor")
    if (weight.is_nested or weight.layout != torch.strided or weight.device.type != "cpu"
            or weight.dtype != torch.float32 or weight.ndim != 2
            or weight.is_conj() or weight.is_neg()):
        raise ValueError("weight must be a dense CPU FP32 matrix")
    rows, cols = weight.shape
    limit, groups, padded_cols = _geometry(rows, cols, bits, group_size)
    if not torch.isfinite(weight).all().item():
        raise ValueError("weight contains nonfinite values")
    # we do not change the source parameters or save grad. The split respects the row limits.
    wide = weight.detach().to(dtype=torch.float64)
    if padded_cols > cols:
        pad = torch.zeros((rows, padded_cols - cols), dtype=torch.float64)
        wide = torch.cat((wide, pad), dim=1)
    wide = wide.reshape(rows, groups, group_size)
    maximum = wide.abs().amax(dim=-1)
    desired = (maximum / limit).clamp_min(_MIN_FP32)
    desired = torch.where(maximum == 0, torch.ones_like(desired), desired)
    scales = desired.to(dtype=torch.float32)
    # cast may round down; nextafter moves the scale by one ULP only.
    # subnormal scales are allowed; if a platform flushes denormals to zero, we fail clearly.
    under = scales.to(torch.float64) * limit < maximum
    scales = torch.where(under, torch.nextafter(scales, torch.full_like(scales, float("inf"))), scales)
    if (not torch.isfinite(scales).all().item() or (scales <= 0).any().item()
            or (scales.to(torch.float64) * limit < maximum).any().item()):
        raise ValueError("cannot represent positive covering FP32 scales (check denormal support)")
    signed = torch.round(wide / scales.to(torch.float64).unsqueeze(-1)).clamp(-limit, limit)
    offset = (signed.to(torch.int16) + limit).to(torch.uint8)
    if bits == 4:
        # each byte = code_j | (code_{j+1} << 4).
        codes = (offset[..., 0::2] | (offset[..., 1::2] << 4)).contiguous()
    else:
        codes = offset.contiguous()
    result = QuantizedMatrix(rows, cols, bits, group_size, codes, scales.contiguous())
    validate_quantized_matrix(result)
    return result


@torch.no_grad()
def dequantize_matrix(q: QuantizedMatrix) -> torch.Tensor:
    """The real expansion back to FP32; removing the padding after the computation.

    FP64 multiplication prevents an intermediate overflow, then we clamp the output to the finite
    FP32 range before the cast. maxabs may be exceeded by a few ULP because s was rounded up,
    at the extreme values; the clamp to the FP32 limit does not raise the error above the source peak.
    We do not claim that this floating-point copy uses integer GEMM computations.
    """
    validate_quantized_matrix(q)
    limit = _qmax(q.bits)
    signed = _unpack_codes(q).to(torch.float64) - limit
    values = (signed * q.scales.to(torch.float64).unsqueeze(-1)).clamp(-_MAX_FP32, _MAX_FP32)
    w = values.reshape(q.rows, -1)[:, :q.cols].to(dtype=torch.float32).contiguous()
    if not torch.isfinite(w).all().item():
        raise ValueError("nonfinite dequantized weights")
    return w
