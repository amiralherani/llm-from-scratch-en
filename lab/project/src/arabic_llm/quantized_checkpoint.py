"""CH32: a container of quantized weights, and a reference for full dequantization to FP32.

We reuse the raw binary CH21 container with JSON and SHA-256, without pickle. We do not save
an FP32 copy of the matrices stored as INT8/INT4 codes. An independent FP32 model is rebuilt
on loading; we have no int4 matrix multiplication kernel and no quantized running memory. The
SHA-256 evidence checks the container's consistency, not an identity signature or proof that it was derived from the source.
The caller supplies the model's configuration and the two expected source fingerprints from an independent trusted record.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from .checkpoint_io import read_checkpoint, write_checkpoint
from .model_config import ModelConfig
from .packed_decoder import PackedDecoderLM
from .precision import PrecisionPolicy
from .sft_checkpoint import _canonical, _validate_weights, _weights_digest, model_digest
from .training_checkpoint import _check_cpu_model
from .weight_quantization import QuantizedMatrix, quantize_matrix, dequantize_matrix, validate_quantized_matrix


_FORMAT = "arabic_llm.quantized_weights"
_VERSION = 1
_ARCH = {"base": 10000.0, "eps": 1e-5, "backend": "sdpa_math", "dtype": "float32"}


def _binding(config, bits, group_size, source_checkpoint_sha256, source_model_sha256):
    """Pinning the architecture, the configuration and the lineage from outside the file to be loaded."""
    if type(config) is not ModelConfig or config.binding_mode != "frozen":
        raise ValueError("quantized checkpoint requires a frozen ModelConfig")
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if type(group_size) is not int or group_size < 2 or group_size % 2:
        raise ValueError("group_size must be a positive even integer >= 2")
    for value in (source_checkpoint_sha256, source_model_sha256):
        if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("expected lowercase source SHA-256 digest")
    return {
        "format": _FORMAT,
        "version": _VERSION,
        "kind": "quantized_weights_only",
        "resumable": False,
        "bits": bits,
        "group_size": group_size,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_model_sha256": source_model_sha256,
        "model_config": config.to_dict(),
        "tokenizer_sha256": config.tokenizer_sha256,
        "architecture": dict(_ARCH),
    }


def _new_fp32_model(config):
    # ordinary parameters have version counters even if the caller is in inference_mode.
    with torch.inference_mode(False):
        m = PackedDecoderLM(config, seed=0, device="cpu", dtype=torch.float32,
                            backend=_ARCH["backend"], base=_ARCH["base"], eps=_ARCH["eps"])
        return m.requires_grad_(False).eval()


def _bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _keys(expected):
    """Expected names independent of the incoming metadata/codes."""
    keys = set()
    for name, template in expected.items():
        if template.ndim == 2:
            keys.update(("codes/" + name, "scales/" + name))
        elif template.ndim == 1:
            keys.add("fp32/" + name)
        else:
            raise ValueError("only rank-2 matrices and rank-1 FP32 weights are supported")
    return keys


def _reconstruct(expected, tensors, bits, group_size):
    """We decode and redo the accounting from the shapes and tensors, not from the file's claims."""
    if set(tensors) != _keys(expected):
        raise ValueError("quantized checkpoint tensor names mismatch")
    rebuilt = {}
    stats = {
        "original_parameter_count": 0,
        "original_fp32_bytes": 0,
        "quantized_matrix_count": 0,
        "passthrough_tensor_count": 0,
        "quantized_parameters": 0,
        "passthrough_parameters": 0,
        "padding_values": 0,
        "code_bytes": 0,
        "scale_bytes": 0,
        "passthrough_bytes": 0,
    }
    for name, template in expected.items():
        stats["original_parameter_count"] += template.numel()
        stats["original_fp32_bytes"] += _bytes(template)
        if template.ndim == 2:
            rows, cols = template.shape
            q = QuantizedMatrix(rows=rows, cols=cols, bits=bits, group_size=group_size,
                                codes=tensors["codes/" + name], scales=tensors["scales/" + name])
            validate_quantized_matrix(q)
            rebuilt[name] = dequantize_matrix(q)
            stats["quantized_matrix_count"] += 1
            stats["quantized_parameters"] += template.numel()
            groups = (cols + group_size - 1) // group_size
            stats["padding_values"] += rows * (groups * group_size - cols)
            stats["code_bytes"] += _bytes(q.codes)
            stats["scale_bytes"] += _bytes(q.scales)
        else:
            w = tensors["fp32/" + name]
            # we keep the normalization parameters in FP32 as they are, and check them before summing the calculations.
            if (w.shape != template.shape or w.dtype != torch.float32
                    or w.device.type != "cpu" or w.layout != torch.strided
                    or not torch.isfinite(w).all().item()):
                raise ValueError("FP32 passthrough shape/dtype/device/value mismatch")
            rebuilt[name] = w.detach().clone()
            stats["passthrough_tensor_count"] += 1
            stats["passthrough_parameters"] += template.numel()
            stats["passthrough_bytes"] += _bytes(w)
    _validate_weights(rebuilt, expected)
    stats["payload_bytes"] = sum(stats[k] for k in ("code_bytes", "scale_bytes", "passthrough_bytes"))
    if stats["payload_bytes"] != sum(_bytes(t) for t in tensors.values()):
        raise ValueError("quantized payload accounting mismatch")
    stats["compression_ratio"] = stats["original_fp32_bytes"] / stats["payload_bytes"]
    return rebuilt, stats


def save_quantized_checkpoint(
    path: str | Path, model: PackedDecoderLM, *, bits: int, group_size: int,
    source_checkpoint_sha256: str, source_model_sha256: str,
    tokenizer_path: str | Path | None = None,
) -> dict:
    """Create a new container only; do not replace any old weight, even if it is valid.

    We check that the given model is the very one with the expected weight fingerprint. The source
    file's fingerprint is brought by the caller after checking the original file (it is not part of this
    function's inputs). We do not carry over train mode, grad or optimizer state. We assume
    a fixed model that does not change from another thread during its conversion.
    """
    destination = Path(path)
    if destination.is_symlink() or destination.exists():
        raise FileExistsError(f"quantized checkpoint destination already exists: {destination}")
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    if (model.backend, model.base, model.eps) != (_ARCH["backend"], _ARCH["base"], _ARCH["eps"]):
        raise ValueError("quantized checkpoint model execution contract mismatch")
    metadata = _binding(model.config, bits, group_size, source_checkpoint_sha256, source_model_sha256)
    if tokenizer_path is not None:
        model.config.validate_tokenizer(tokenizer_path)
    if model_digest(model) != source_model_sha256:
        raise ValueError("source model digest mismatch")
    expected = _new_fp32_model(model.config).state_dict()
    weights = dict(model.state_dict())
    _validate_weights(weights, expected)
    _keys(expected)
    tensors = {}
    for name, weight in weights.items():
        if weight.ndim == 2:
            q = quantize_matrix(weight, bits=bits, group_size=group_size)
            tensors["codes/" + name] = q.codes
            tensors["scales/" + name] = q.scales
        else:
            tensors["fp32/" + name] = weight.detach().clone()
    rebuilt, stats = _reconstruct(expected, tensors, bits, group_size)
    metadata.update(stats=stats, quantized_payload_sha256=_weights_digest(tensors),
                    reconstructed_model_sha256=_weights_digest(rebuilt))
    if model_digest(model) != source_model_sha256:
        raise ValueError("source model changed during quantization")
    # writing CH21 to an independent temporary path, then an atomic link that fails if a new target appeared.
    # we promise no file persistence on power loss, and we do not use target replacement.
    with TemporaryDirectory(prefix=".ch32_", dir=destination.parent) as temp:
        scratch = Path(temp) / "quantized.ckpt"
        write_checkpoint(scratch, metadata, tensors)
        os.link(scratch, destination)
    return metadata


def load_quantized_checkpoint(
    path: str | Path, *, model_config: ModelConfig, bits: int, group_size: int,
    source_checkpoint_sha256: str, source_model_sha256: str,
    tokenizer_path: str | Path | None = None,
) -> tuple[PackedDecoderLM, dict]:
    """Return a full, independent CPU/FP32 model in eval with requires_grad=False.

    Supply the configuration and the lineage fingerprints from an outside record, not from the untrusted container.
    The checker rereads every byte and checks the structure, the codes, the size calculations
    and two fingerprints; this is internal consistency, not a digital authentication. When tokenizer_path is passed
    we check its bytes and vocabulary too; otherwise the fingerprint is linked through the configuration only.
    """
    binding = _binding(model_config, bits, group_size, source_checkpoint_sha256, source_model_sha256)
    if tokenizer_path is not None:
        model_config.validate_tokenizer(tokenizer_path)
    metadata, tensors = read_checkpoint(path)
    extra = {"stats", "quantized_payload_sha256", "reconstructed_model_sha256"}
    if set(metadata) != set(binding) | extra or _canonical({k: metadata[k] for k in binding}) != _canonical(binding):
        raise ValueError("quantized checkpoint lineage binding mismatch")
    if _weights_digest(tensors) != metadata["quantized_payload_sha256"]:
        raise ValueError("quantized payload digest mismatch")
    model = _new_fp32_model(model_config)
    with torch.inference_mode(False):
        rebuilt, stats = _reconstruct(model.state_dict(), tensors, bits, group_size)
        if _canonical(stats) != _canonical(metadata["stats"]):
            raise ValueError("quantized checkpoint stats mismatch")
        if _weights_digest(rebuilt) != metadata["reconstructed_model_sha256"]:
            raise ValueError("reconstructed model digest mismatch")
        model.load_state_dict(rebuilt, strict=True)
    if model_digest(model) != metadata["reconstructed_model_sha256"]:
        raise ValueError("loaded model digest mismatch")
    return model, metadata
