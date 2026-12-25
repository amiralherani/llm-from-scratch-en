"""CH25: saving only the SFT weights in the restricted CH21 container (not resuming training)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import torch

from .checkpoint_io import CHUNK_BYTES, write_checkpoint, read_checkpoint
from .model_config import ModelConfig
from .packed_decoder import PackedDecoderLM
from .precision import PrecisionPolicy
from .training_checkpoint import _check_cpu_model

_FORMAT = "arabic_llm.sft_weights"
_VERSION = 1
# the reference CH25 execution contract; these values may not be changed silently on loading.
_ARCH = {"base": 10000.0, "eps": 1e-5, "backend": "sdpa_math", "dtype": "float32"}


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class SFTBinding:
    """The weights' lineage link and the source of their choice; it holds no optimizer or RNG state.

    The hashed fields point to artifacts checked when the run was built. The expected link
    is not taken from an untrusted checkpoint; the reader supplies it independently of it.
    """
    model_config: ModelConfig
    tokenizer_sha256: str
    template_sha256: str
    dataset_manifest_sha256: str
    dataset_fingerprint: str
    base_checkpoint_sha256: str
    sft_config_sha256: str
    selected_epoch: int
    selected_updates: int
    selected_val_nll: float

    def __post_init__(self) -> None:
        if type(self.model_config) is not ModelConfig or self.model_config.binding_mode != "frozen":
            raise ValueError("SFT requires a frozen ModelConfig")
        for name in ("tokenizer_sha256", "template_sha256", "dataset_manifest_sha256",
                     "dataset_fingerprint", "base_checkpoint_sha256", "sft_config_sha256"):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if self.tokenizer_sha256 != self.model_config.tokenizer_sha256:
            raise ValueError("binding tokenizer digest differs from model_config")
        for name in ("selected_epoch", "selected_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        nll = self.selected_val_nll
        if type(nll) is not float or not math.isfinite(nll) or nll < 0:
            raise ValueError("selected_val_nll must be a finite nonnegative float")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> SFTBinding:
        if type(value) is not dict:
            raise ValueError("binding must be an object")
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise ValueError("SFT binding fields mismatch")
        fields = dict(value)
        fields["model_config"] = ModelConfig.from_dict(fields["model_config"])
        return cls(**fields)


def _weights_digest(weights: dict[str, torch.Tensor]) -> str:
    """The same CH22/23 fingerprint, including the name, shape, type and bytes of each parameter."""
    hashes = {}
    for name, tensor in weights.items():
        # chunking the bytes limits the temporary Python list without changing the CH22/23 fingerprint.
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest = sha256()
        for chunk in raw.split(CHUNK_BYTES):
            digest.update(bytes(chunk.tolist()))
        hashes[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "sha256": digest.hexdigest()}
    return sha256(_canonical(hashes)).hexdigest()


def model_digest(model: PackedDecoderLM) -> str:
    return _weights_digest(dict(model.state_dict()))


def _fresh(config: ModelConfig) -> PackedDecoderLM:
    return PackedDecoderLM(config, seed=0, device="cpu", dtype=torch.float32,
                           backend=_ARCH["backend"], base=_ARCH["base"], eps=_ARCH["eps"])


def _validate_weights(weights: dict[str, torch.Tensor],
                      expected: dict[str, torch.Tensor]) -> None:
    if set(weights) != set(expected):
        raise ValueError("SFT checkpoint weight names mismatch")
    for name, weight in weights.items():
        reference = expected[name]
        if (weight.shape != reference.shape or weight.dtype != reference.dtype
                or weight.device.type != "cpu" or weight.layout != torch.strided):
            raise ValueError(f"SFT checkpoint shape/dtype/device mismatch: {name}")
        if not torch.isfinite(weight).all().item():
            raise ValueError(f"SFT checkpoint nonfinite weight: {name}")


def save_sft_checkpoint(path: str | Path, model: PackedDecoderLM, binding: SFTBinding) -> None:
    if type(binding) is not SFTBinding:
        raise TypeError("binding must be an SFTBinding")
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    if model.config != binding.model_config:
        raise ValueError("model config differs from SFT binding")
    if (model.backend, model.base, model.eps) != (_ARCH["backend"], _ARCH["base"], _ARCH["eps"]):
        raise ValueError("model execution contract differs from CH25")
    # matching the structure with an independent reference model before any writing.
    reference = _fresh(binding.model_config)
    weights = dict(model.state_dict())
    _validate_weights(weights, dict(reference.state_dict()))
    metadata = {"format": _FORMAT, "version": _VERSION, "kind": "weights_only",
                "resumable": False, "binding": binding.to_dict(),
                "architecture": dict(_ARCH), "model_sha256": _weights_digest(weights)}
    write_checkpoint(path, metadata, {"model/" + name: weight for name, weight in weights.items()})


def load_sft_checkpoint(path: str | Path, expected_binding: SFTBinding, *,
                        tokenizer_path: str | Path) -> PackedDecoderLM:
    """Returns a new CPU/FP32 model in eval; all the parameters can be trained.

    No optimizer, no moments, no update schedule, and no random restore or unit mode
    according to the saved weights. The container's hash is integrity, not a signature of authenticity.
    """
    if type(expected_binding) is not SFTBinding:
        raise TypeError("expected_binding must be an SFTBinding")
    expected_binding.model_config.validate_tokenizer(tokenizer_path)
    metadata, tensors = read_checkpoint(path)
    if type(metadata) is not dict or set(metadata) != {
        "format", "version", "kind", "resumable", "binding", "architecture", "model_sha256"
    }:
        raise ValueError("SFT weights metadata fields mismatch")
    if (metadata["format"] != _FORMAT or type(metadata["version"]) is not int
            or metadata["version"] != _VERSION or metadata["kind"] != "weights_only"
            or metadata["resumable"] is not False
            or _canonical(metadata["architecture"]) != _canonical(_ARCH)):
        raise ValueError("unsupported SFT weights checkpoint contract")
    supplied = SFTBinding.from_dict(metadata["binding"])
    if _canonical(supplied.to_dict()) != _canonical(expected_binding.to_dict()):
        raise ValueError("SFT lineage binding mismatch")
    model = _fresh(expected_binding.model_config)
    # we accept no optimizer keys or any other state besides the expected weights.
    if set(tensors) != {"model/" + name for name in model.state_dict()}:
        raise ValueError("SFT checkpoint weight names mismatch")
    weights = {name[6:]: weight for name, weight in tensors.items()}
    _validate_weights(weights, dict(model.state_dict()))
    if _weights_digest(weights) != metadata["model_sha256"]:
        raise ValueError("SFT checkpoint model digest mismatch")
    model.load_state_dict(weights, strict=True)
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    model.eval()
    return model
