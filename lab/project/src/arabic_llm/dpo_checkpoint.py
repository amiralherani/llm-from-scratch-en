"""CH26: saving only the DPO policy weights in the restricted CH21 container (not resuming training)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from pathlib import Path
import re


from .checkpoint_io import write_checkpoint, read_checkpoint
from .sft_checkpoint import _ARCH, _canonical, _fresh, _validate_weights, _weights_digest
from .model_config import ModelConfig
from .packed_decoder import PackedDecoderLM
from .precision import PrecisionPolicy
from .training_checkpoint import _check_cpu_model

_FORMAT = "arabic_llm.dpo_weights"
_VERSION = 1
@dataclass(frozen=True, slots=True)
class DPOBinding:
    """The weights' lineage link and the source of their choice; it holds no optimizer or RNG state.

    The hashed fields point to artifacts checked when the run was built. The expected link
    is not taken from an untrusted checkpoint; the reader supplies it independently of it.
    """
    model_config: ModelConfig
    tokenizer_sha256: str
    template_sha256: str
    dataset_manifest_sha256: str
    dataset_fingerprint: str
    sft_checkpoint_sha256: str
    reference_model_sha256: str
    dpo_config_sha256: str
    beta: float
    selected_epoch: int
    selected_updates: int
    selected_val_loss: float

    def __post_init__(self) -> None:
        if type(self.model_config) is not ModelConfig or self.model_config.binding_mode != "frozen":
            raise ValueError("DPO requires a frozen ModelConfig")
        for name in ("tokenizer_sha256", "template_sha256", "dataset_manifest_sha256",
                     "dataset_fingerprint", "sft_checkpoint_sha256", "reference_model_sha256", "dpo_config_sha256"):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if self.tokenizer_sha256 != self.model_config.tokenizer_sha256:
            raise ValueError("binding tokenizer digest differs from model_config")
        if type(self.beta) is not float or not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("beta must be a finite positive float")
        for name in ("selected_epoch", "selected_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        loss = self.selected_val_loss
        if type(loss) is not float or not math.isfinite(loss) or loss < 0:
            raise ValueError("selected_val_loss must be a finite nonnegative float")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> DPOBinding:
        if type(value) is not dict:
            raise ValueError("binding must be an object")
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise ValueError("DPO binding fields mismatch")
        fields = dict(value)
        fields["model_config"] = ModelConfig.from_dict(fields["model_config"])
        return cls(**fields)


def save_dpo_checkpoint(path: str | Path, policy: PackedDecoderLM, binding: DPOBinding) -> None:
    if type(binding) is not DPOBinding:
        raise TypeError("binding must be a DPOBinding")
    model = policy
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    if model.config != binding.model_config:
        raise ValueError("model config differs from DPO binding")
    if (model.backend, model.base, model.eps) != (_ARCH["backend"], _ARCH["base"], _ARCH["eps"]):
        raise ValueError("model execution contract differs from CH26")
    # matching the structure with an independent reference model before any writing.
    reference = _fresh(binding.model_config)
    weights = dict(model.state_dict())
    _validate_weights(weights, dict(reference.state_dict()))
    metadata = {"format": _FORMAT, "version": _VERSION, "kind": "weights_only",
                "resumable": False, "binding": binding.to_dict(),
                "architecture": dict(_ARCH), "model_sha256": _weights_digest(weights)}
    write_checkpoint(path, metadata, {"model/" + name: weight for name, weight in weights.items()})


def load_dpo_checkpoint(path: str | Path, expected_binding: DPOBinding, *,
                        tokenizer_path: str | Path) -> PackedDecoderLM:
    """Returns a new CPU/FP32 model in eval; all the parameters can be trained.

    No optimizer, no moments, no update schedule, and no random restore or unit mode
    according to the saved weights. The container's hash is integrity, not a signature of authenticity.
    """
    if type(expected_binding) is not DPOBinding:
        raise TypeError("expected_binding must be a DPOBinding")
    expected_binding.model_config.validate_tokenizer(tokenizer_path)
    metadata, tensors = read_checkpoint(path)
    if type(metadata) is not dict or set(metadata) != {
        "format", "version", "kind", "resumable", "binding", "architecture", "model_sha256"
    }:
        raise ValueError("DPO weights metadata fields mismatch")
    if (metadata["format"] != _FORMAT or type(metadata["version"]) is not int
            or metadata["version"] != _VERSION or metadata["kind"] != "weights_only"
            or metadata["resumable"] is not False
            or _canonical(metadata["architecture"]) != _canonical(_ARCH)):
        raise ValueError("unsupported DPO weights checkpoint contract")
    supplied = DPOBinding.from_dict(metadata["binding"])
    if _canonical(supplied.to_dict()) != _canonical(expected_binding.to_dict()):
        raise ValueError("DPO lineage binding mismatch")
    model = _fresh(expected_binding.model_config)
    # we accept no optimizer keys or any other state besides the expected weights.
    if set(tensors) != {"model/" + name for name in model.state_dict()}:
        raise ValueError("DPO checkpoint weight names mismatch")
    weights = {name[6:]: weight for name, weight in tensors.items()}
    _validate_weights(weights, dict(model.state_dict()))
    if _weights_digest(weights) != metadata["model_sha256"]:
        raise ValueError("DPO checkpoint model digest mismatch")
    model.load_state_dict(weights, strict=True)
    _check_cpu_model(model, PrecisionPolicy("fp32"))
    model.eval()
    return model
