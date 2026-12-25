"""Saving the CH11 weights without pickle: FP32 binary and a JSON metadata list."""
from __future__ import annotations

from array import array
from dataclasses import asdict, fields
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
import sys
from tempfile import mkstemp

import torch

from .classical_decoder import ClassicalConfig, ClassicalDecoderLM

WEIGHTS_FILE = "classical_weights.f32"
MANIFEST_FILE = "classical_checkpoint.json"
FORMAT = "arabic_llm.classical_checkpoint"
MAX_MANIFEST_BYTES = 256 * 1024
MAX_WEIGHTS_BYTES = 64 * 1024 * 1024
CONFIG_FIELDS = {f.name for f in fields(ClassicalConfig)}
MANIFEST_FIELDS = {
    "format", "version", "kind", "model_config", "dtype", "byte_order",
    "weights_file", "weights_sha256", "weights_bytes", "parameter_count",
    "parameters", "tokenizer_sha256", "training_config_sha256", "epoch",
    "optimizer_steps",
}


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected lowercase SHA-256 digest")
    return value


def _counter(value: int, name: str) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be an integer in [0,2**63)")
    return value


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON checkpoint key")
        result[key] = value
    return result


def _forbid_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _config(value: dict) -> ClassicalConfig:
    """Teaching limits that protect the loader from an excessive allocation request before the model is built."""
    if not isinstance(value, dict) or set(value) != CONFIG_FIELDS:
        raise ValueError("invalid model configuration fields")
    cfg = ClassicalConfig(**value)
    limits = dict(vocab_size=65536, max_context=4096, embedding_dim=1024,
                  hidden_dim=8192, num_layers=64)
    if any(getattr(cfg, key) > limit for key, limit in limits.items()):
        raise ValueError("configuration exceeds CH11 checkpoint limits")
    if cfg.expected_parameter_count * 4 > MAX_WEIGHTS_BYTES:
        raise ValueError("configuration exceeds checkpoint byte limit")
    return cfg


def _layout(cfg: ClassicalConfig) -> list[dict]:
    """A schema independent of loading the file: the sizes and names of all the CH10 parameters."""
    v, t, d, f = cfg.vocab_size, cfg.max_context, cfg.embedding_dim, cfg.hidden_dim
    shapes = {
        "position_weight": [t, d],
        "lm_head_weight": [v, d],
        "token_embedding.weight": [v, d],
        "final_norm.weight": [d],
        "final_norm.bias": [d],
    }
    for i in range(cfg.num_layers):
        prefix = f"blocks.{i}."
        block = {
            "norm1.weight": [d], "norm1.bias": [d],
            "attention.out_weight": [d, d],
            "attention.qkv.q_weight": [d, d],
            "attention.qkv.k_weight": [d, d],
            "attention.qkv.v_weight": [d, d],
            "norm2.weight": [d], "norm2.bias": [d],
            "ffn.up_weight": [f, d], "ffn.up_bias": [f],
            "ffn.down_weight": [d, f], "ffn.down_bias": [d],
        }
        shapes.update((prefix + key, shape) for key, shape in block.items())
    result = []
    offset = 0
    for name in sorted(shapes):
        shape = shapes[name]
        size = 4 * prod(shape)
        result.append({"name": name, "shape": shape, "offset_bytes": offset,
                       "nbytes": size})
        offset += size
    if offset != 4 * cfg.expected_parameter_count:
        raise RuntimeError("internal checkpoint layout mismatch")
    return result


def _verify_layout(value, expected) -> None:
    if not isinstance(value, list) or len(value) != len(expected):
        raise ValueError("invalid checkpoint parameter list")
    for actual, spec in zip(value, expected):
        if not isinstance(actual, dict) or set(actual) != set(spec):
            raise ValueError("invalid checkpoint parameter entry")
        if (type(actual["offset_bytes"]) is not int or
                type(actual["nbytes"]) is not int or
                not isinstance(actual["shape"], list) or
                not all(type(d) is int for d in actual["shape"]) or actual != spec):
            raise ValueError("checkpoint parameter name, shape or offset mismatch")


def _model_parameters(model: ClassicalDecoderLM, layout: list[dict]) -> dict:
    params = dict(model.named_parameters())
    if set(params) != {spec["name"] for spec in layout}:
        raise ValueError("model parameter names differ from checkpoint layout")
    # we do not drop an unexpected persistent buffer from the file.
    if set(model.state_dict()) != set(params):
        raise ValueError("model contains unexpected persistent state")
    for spec in layout:
        p = params[spec["name"]]
        if (list(p.shape) != spec["shape"] or p.layout != torch.strided or
                p.device.type != "cpu" or p.dtype != torch.float32):
            raise ValueError("checkpoint requires CPU FP32 classical parameters")
        if not torch.isfinite(p).all().item():
            raise ValueError("checkpoint parameter contains nonfinite values")
    return params


def _raw_bytes(params: dict, layout: list[dict]) -> bytes:
    raw = bytearray()
    for spec in layout:
        flat = params[spec["name"]].detach().contiguous().view(-1)
        # small batches, so that we do not build a Python list the size of the whole matrix.
        for chunk in flat.split(65536):
            a = array("f", chunk.tolist())
            if a.itemsize != 4:
                raise RuntimeError("platform float is not 4 bytes")
            if sys.byteorder != "little":
                a.byteswap()
            raw.extend(a.tobytes())
    return bytes(raw)


def _write_atomic(path: Path, data: bytes) -> None:
    fd, name = mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _read_bounded(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("checkpoint requires a regular nonsymlink file")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("checkpoint file exceeds size bound")
    return raw


def save_classical_checkpoint(
    model: ClassicalDecoderLM, directory: str | Path, *,
    tokenizer_sha256: str, training_config_sha256: str,
    epoch: int, optimizer_steps: int,
) -> dict:
    """Saving a full inference state with the weights only; we do not save AdamW or RNG.

    Each file is replaced atomically on its own; the metadata list is written last. Publishing
    the two files is not one transaction, so we do not support simultaneous writers or readers.
    """
    if not isinstance(model, ClassicalDecoderLM):
        raise TypeError("expected ClassicalDecoderLM")
    cfg = _config(asdict(model.config))
    tokenizer_sha256 = _digest(tokenizer_sha256)
    training_config_sha256 = _digest(training_config_sha256)
    epoch = _counter(epoch, "epoch")
    optimizer_steps = _counter(optimizer_steps, "optimizer_steps")
    layout = _layout(cfg)
    params = _model_parameters(model, layout)
    raw = _raw_bytes(params, layout)
    if len(raw) != cfg.expected_parameter_count * 4:
        raise RuntimeError("serialized checkpoint size mismatch")
    manifest = {
        "format": FORMAT, "version": 1, "kind": "inference_weights_only",
        "model_config": asdict(cfg), "dtype": "float32", "byte_order": "little",
        "weights_file": WEIGHTS_FILE, "weights_bytes": len(raw),
        "weights_sha256": sha256(raw).hexdigest(),
        "parameter_count": cfg.expected_parameter_count, "parameters": layout,
        "tokenizer_sha256": tokenizer_sha256,
        "training_config_sha256": training_config_sha256,
        "epoch": epoch, "optimizer_steps": optimizer_steps,
    }
    data = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("checkpoint manifest exceeds size bound")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _write_atomic(directory / WEIGHTS_FILE, raw)
    _write_atomic(directory / MANIFEST_FILE, data)
    return manifest


def load_classical_checkpoint(
    directory: str | Path, *, expected_tokenizer_sha256: str,
    expected_training_config_sha256: str | None = None,
) -> tuple[ClassicalDecoderLM, dict]:
    """Checks the data before allocating the model; SHA-256 is not a digital authentication.

    The restored model is in eval() on CPU FP32; starting a new training is possible,
    but resuming AdamW from the saved step is not supported.
    """
    directory = Path(directory)
    tok_hash = _digest(expected_tokenizer_sha256)
    train_hash = (None if expected_training_config_sha256 is None else
                  _digest(expected_training_config_sha256))
    raw_json = _read_bounded(directory / MANIFEST_FILE, MAX_MANIFEST_BYTES)
    manifest = json.loads(raw_json.decode("utf-8"), object_pairs_hook=_unique_json,
                          parse_constant=_forbid_json_constant)
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        raise ValueError("invalid checkpoint manifest fields")
    expected = {
        "format": FORMAT, "version": 1, "kind": "inference_weights_only",
        "dtype": "float32", "byte_order": "little", "weights_file": WEIGHTS_FILE,
        "tokenizer_sha256": tok_hash,
    }
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError("checkpoint format or tokenizer provenance mismatch")
    if type(manifest["version"]) is not int:
        raise ValueError("invalid checkpoint version")
    for name in ("epoch", "optimizer_steps", "parameter_count", "weights_bytes"):
        _counter(manifest[name], name)
    stored_train_hash = _digest(manifest["training_config_sha256"])
    if train_hash is not None and stored_train_hash != train_hash:
        raise ValueError("training configuration SHA-256 mismatch")
    digest = _digest(manifest["weights_sha256"])
    cfg = _config(manifest["model_config"])
    layout = _layout(cfg)
    _verify_layout(manifest["parameters"], layout)
    nbytes = 4 * cfg.expected_parameter_count
    if (manifest["parameter_count"] != cfg.expected_parameter_count or
            manifest["weights_bytes"] != nbytes):
        raise ValueError("checkpoint parameter count or byte length mismatch")
    raw = _read_bounded(directory / WEIGHTS_FILE, nbytes)
    if len(raw) != nbytes:
        raise ValueError("checkpoint byte length mismatch")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("checkpoint weights SHA-256 mismatch")
    native_bytes = bytearray(raw)
    if sys.byteorder != "little":
        a = array("f")
        if a.itemsize != 4:
            raise RuntimeError("platform float is not 4 bytes")
        a.frombytes(raw)
        a.byteswap()
        native_bytes = bytearray(a.tobytes())
    weights = torch.frombuffer(native_bytes, dtype=torch.float32)
    if not torch.isfinite(weights).all().item():
        raise ValueError("checkpoint contains nonfinite values")
    model = ClassicalDecoderLM(cfg, dtype=torch.float32, device="cpu")
    params = _model_parameters(model, layout)
    with torch.no_grad():
        for spec in layout:
            start = spec["offset_bytes"] // 4
            count = spec["nbytes"] // 4
            params[spec["name"]].copy_(weights[start:start + count].reshape(spec["shape"]))
    model.eval()
    return model, manifest
