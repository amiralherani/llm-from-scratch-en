"""A fixed configuration contract for the CH04 architecture, linked to the real vocabulary when needed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .tokenizer import ByteBPETokenizer


def _reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field: {name}")
        result[name] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"nonstandard JSON number: {value}")


_FIXED = {
    "norm": "pre_rmsnorm_with_final_rmsnorm",
    "position": "rope",
    "attention": "causal_gqa",
    "activation": "swiglu",
}


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """A fixed design that can be checked, not a built model or a training result.

    frozen: matching SHA-256 and a given vocabulary size that can be checked.
    design_only: a design assumption with no binding tokenizer file or execution claim.
    """

    profile: str
    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden_dim: int
    binding_mode: str
    norm: str = "pre_rmsnorm_with_final_rmsnorm"
    position: str = "rope"
    attention: str = "causal_gqa"
    activation: str = "swiglu"
    tie_embeddings: bool = True
    linear_bias: bool = False
    tokenizer_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.profile) is not str
            or not self.profile.strip()
            or self.profile != self.profile.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in self.profile)
        ):
            raise ValueError("profile must be a nonblank name without outer whitespace or ASCII controls")
        try:
            self.profile.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("profile must be valid UTF-8 text") from exc

        for name in (
            "vocab_size", "context_length", "d_model", "n_layers",
            "n_q_heads", "n_kv_heads", "head_dim", "ffn_hidden_dim",
        ):
            value = getattr(self, name)
            # bool inherits from int in Python; we do not accept True as a number of layers or an ID.
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if self.vocab_size < ByteBPETokenizer.BASE_VOCAB_SIZE:
            raise ValueError("vocab_size cannot be smaller than tokenizer base vocabulary")
        if self.d_model != self.n_q_heads * self.head_dim:
            raise ValueError("d_model must equal n_q_heads * head_dim")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim in this architecture")

        for name, expected in _FIXED.items():
            value = getattr(self, name)
            if type(value) is not str or value != expected:
                raise ValueError(f"{name} must be {expected!r} for the CH04 budget architecture")
        if type(self.tie_embeddings) is not bool:
            raise ValueError("tie_embeddings must be boolean")
        if self.linear_bias is not False:
            raise ValueError("linear_bias must be false for the CH04 budget architecture")

        if type(self.binding_mode) is not str or self.binding_mode not in ("frozen", "design_only"):
            raise ValueError("binding_mode must be 'frozen' or 'design_only'")
        if self.binding_mode == "frozen":
            if type(self.tokenizer_sha256) is not str or re.fullmatch(
                r"[0-9a-f]{64}", self.tokenizer_sha256
            ) is None:
                raise ValueError("frozen requires a 64-character lowercase SHA-256 hex digest")
        elif self.tokenizer_sha256 is not None:
            raise ValueError("design_only must have tokenizer_sha256=null")

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModelConfig:
        """Check all the fields: a missing or extra field is an error, even with default values."""
        if not isinstance(payload, Mapping):
            raise ValueError("model config must be a JSON object")
        expected = {field.name for field in fields(cls)}
        supplied = set(payload.keys())
        if expected != supplied:
            missing = sorted(expected - supplied)
            unknown = sorted(repr(key) for key in supplied - expected)
            raise ValueError(f"invalid model config fields; missing={missing}, unknown={unknown}")
        return cls(**dict(payload))

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        """Reading and checking the configuration's structure only; it does not mean the tokenizer file is documented yet."""
        payload = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_fields,
            parse_constant=_reject_nonfinite,
        )
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, object]:
        """An independent copy of the fields; changing it does not change the fixed configuration."""
        return asdict(self)

    def validate_tokenizer(self, path: str | Path) -> ByteBPETokenizer:
        """Check the real tokenizer bytes and its vocabulary, then return a tokenizer from the same bytes."""
        if self.binding_mode != "frozen":
            raise ValueError("design_only does not bind a tokenizer artifact")

        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.tokenizer_sha256:
            raise ValueError("tokenizer SHA-256 mismatch")
        # we load the very copy of the bytes we checked; we do not reread the original file.
        # we reuse the Chapter 1 loader and its structural check without changing its interface.
        with TemporaryDirectory(prefix="arabic_llm_tokenizer_") as temp:
            snapshot = Path(temp) / "tokenizer.json"
            snapshot.write_bytes(raw)
            tokenizer = ByteBPETokenizer.load(snapshot)
        if tokenizer.vocab_size != self.vocab_size:
            raise ValueError(
                f"tokenizer vocabulary mismatch: config={self.vocab_size}, "
                f"artifact={tokenizer.vocab_size}"
            )
        return tokenizer


def load_model_config(
    path: str | Path, *, tokenizer_path: str | Path | None = None
) -> ModelConfig:
    """The preferred path for the configuration: it needs a checked link in frozen, without guessing a path."""
    config = ModelConfig.from_json(path)
    if config.binding_mode == "frozen":
        if tokenizer_path is None:
            raise ValueError("frozen config requires tokenizer_path")
        config.validate_tokenizer(tokenizer_path)
    elif tokenizer_path is not None:
        raise ValueError("design_only cannot be bound to tokenizer_path")
    return config
