"""Portable, non-pickle checkpoint for the CH05 Bigram matrix.

SHA-256 detects mismatch/corruption relative to expected provenance.
It does not authenticate an author or protect a manifest from malicious rewriting.
"""
from __future__ import annotations

from array import array
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import torch

from .bigram import BigramLM

WEIGHTS_FILE = "bigram_weights.f32"
MANIFEST_FILE = "bigram_checkpoint.json"
FORMAT = "arabic_llm.bigram_checkpoint"
FIELDS = {"format", "version", "vocab_size", "shape", "dtype", "byte_order",
          "weights_file", "weights_sha256", "weights_bytes",
          "tokenizer_sha256", "experiment_sha256"}


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _unique_json(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate checkpoint manifest key")
        result[k] = v
    return result


def _weight_bytes(weight: torch.Tensor) -> bytes:
    if weight.dtype != torch.float32 or not torch.isfinite(weight).all().item():
        raise ValueError("checkpoint requires finite FP32 weights")
    a = array("f", weight.detach().cpu().contiguous().view(-1).tolist())
    if a.itemsize != 4:
        raise RuntimeError("platform float is not 4 bytes")
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def save_bigram_checkpoint(model: BigramLM, directory: str | Path, *,
                           tokenizer_sha256: str, experiment_sha256: str) -> dict:
    """Write raw numeric matrix then JSON manifest; no pickle."""
    if not isinstance(model, BigramLM):
        raise TypeError("expected BigramLM")
    tokenizer_sha256 = _digest(tokenizer_sha256)
    experiment_sha256 = _digest(experiment_sha256)
    vocab = model.vocab_size
    if tuple(model.weight.shape) != (vocab, vocab):
        raise ValueError("weight shape mismatch")
    raw = _weight_bytes(model.weight)
    manifest = {
        "format": FORMAT, "version": 1, "vocab_size": vocab,
        "shape": [vocab, vocab], "dtype": "float32", "byte_order": "little",
        "weights_file": WEIGHTS_FILE, "weights_sha256": sha256(raw).hexdigest(),
        "weights_bytes": len(raw), "tokenizer_sha256": tokenizer_sha256,
        "experiment_sha256": experiment_sha256,
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / WEIGHTS_FILE).write_bytes(raw)
    (directory / MANIFEST_FILE).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_bigram_checkpoint(directory: str | Path, *, expected_vocab_size: int,
                           expected_tokenizer_sha256: str,
                           expected_experiment_sha256: str) -> BigramLM:
    """Fail closed on schema, length, hash, tokenizer, experiment or finite-value mismatch."""
    if type(expected_vocab_size) is not int or expected_vocab_size < 1:
        raise ValueError("expected_vocab_size must be an integer >=1")
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST_FILE).read_bytes(),
                          object_pairs_hook=_unique_json)
    if not isinstance(manifest, dict) or set(manifest) != FIELDS:
        raise ValueError("invalid checkpoint manifest fields")
    v = expected_vocab_size
    nbytes = v * v * 4
    expected = {
        "format": FORMAT, "version": 1, "vocab_size": v, "shape": [v, v],
        "dtype": "float32", "byte_order": "little", "weights_file": WEIGHTS_FILE,
        "weights_bytes": nbytes,
        "tokenizer_sha256": _digest(expected_tokenizer_sha256),
        "experiment_sha256": _digest(expected_experiment_sha256),
    }
    if any(manifest[k] != value for k, value in expected.items()):
        raise ValueError("checkpoint provenance or shape mismatch")
    for key in ("version", "vocab_size", "weights_bytes"):
        if type(manifest[key]) is not int:
            raise ValueError("invalid checkpoint integer")
    if not all(type(d) is int for d in manifest["shape"]):
        raise ValueError("invalid checkpoint dimension")
    raw = (directory / WEIGHTS_FILE).read_bytes()
    if len(raw) != nbytes:
        raise ValueError("checkpoint byte length mismatch")
    if sha256(raw).hexdigest() != _digest(manifest["weights_sha256"]):
        raise ValueError("checkpoint weights SHA-256 mismatch")
    a = array("f")
    if a.itemsize != 4:
        raise RuntimeError("platform float is not 4 bytes")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    weights = torch.tensor(a, dtype=torch.float32).reshape(v, v)
    if not torch.isfinite(weights).all().item():
        raise ValueError("checkpoint contains nonfinite values")
    model = BigramLM(v)
    with torch.no_grad():
        model.weight.copy_(weights)
    return model
