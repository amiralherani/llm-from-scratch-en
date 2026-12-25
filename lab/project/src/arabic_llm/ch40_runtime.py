"""CH40: a local teaching run of the pinned CH38/39 weights, with no quality upgrade.

The authority to choose the weight is the user's/host's alone: base, sft or dpo, explicitly.
We load the model once per session and build a new KV Cache for each request.
We give the generated text no power to call a tool, even if it looks like valid JSON.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import MappingProxyType

from .chat_template import Message, encode_prompt
from .tool_runtime import Call, ProtocolError, ToolPolicy, execute_call, parse_envelope

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("base", "sft", "dpo")
CONTEXT_LENGTH = 256
VOCAB_SIZE = 1024
PARAMETERS = 918656
MAX_INPUT_BYTES = 4096
SEED = 4001
QUALITY_WARNING_AR = (
    "Experimental teaching weights, not a trusted assistant: in the held-out CH39 test "
    "no stage got a right answer (0/24 for each stage) or a valid tool schema "
    "(0/6 for each stage). Do not run any output or rely on it to make a decision."
)
# the fingerprints of the earlier release; the package report does not choose them automatically.
CHECKPOINT_PATHS = MappingProxyType({
    "base": "artifacts/ch38/terminal.ckpt",
    "sft": "artifacts/ch39/sft.ckpt",
    "dpo": "artifacts/ch39/dpo.ckpt",
})
MODEL_DIGESTS = MappingProxyType({
    "base": "02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d",
    "sft": "bc468a7200370c0cecd5fcae90da7f47543e76c5cd854967dacb843a7b702da8",
    "dpo": "663c9f10e6cb704f1eb92c758986a96b6b45c8291fd9eba2300edc55868b2bb7",
})
TOKENIZER_PATH = "artifacts/ch38/tokenizer.json"
TOKENIZER_SHA = "fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c"
FROZEN_FILES = MappingProxyType({
    TOKENIZER_PATH: TOKENIZER_SHA,
    "artifacts/ch38/model_config.json":
        "70eb31554ef859f90671436335f4234e27a9742ff9c2d9a4959d9838a1783500",
    "artifacts/ch38/training_report.json":
        "8b3f7281960c67f272c35c7e20f74c2215b9b5b6d008717fd22f06ebb80c52ea",
    "configs/capstone/ch39_training.json":
        "be2d36977d80921525af7f2b29cdd6f5494d858cb6a63803b54daa5c6c646138",
    "artifacts/ch39/training_report.json":
        "38f28e7a8844271ee23cc4565e820aa47e17364f84548e127c29a0c16929d203",
    CHECKPOINT_PATHS["base"]:
        "32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02",
    CHECKPOINT_PATHS["sft"]:
        "bf39df5858eaae76ac1dc72b5823ad03772d988e58a070ac4f132080dca63a04",
    CHECKPOINT_PATHS["dpo"]:
        "776e9a9069ebe6a4c2025eed58be698a8460a995f12d31b989c1346523873061",
})


def verify_frozen_files(root: str | Path = ROOT) -> dict[str, str]:
    """A check independent of the local report; it is not a signature or trust in modified code."""
    root = Path(root)
    checked = {}
    for name, expected in FROZEN_FILES.items():
        actual = sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"CH40 frozen file digest mismatch: {name}")
        checked[name] = actual
    return checked


def _stage(stage: str) -> str:
    if type(stage) is not str or stage not in STAGES:
        raise ValueError("explicit stage must be base, sft or dpo")
    return stage


def _text(value: str, name: str) -> int:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    if len(value) > MAX_INPUT_BYTES:
        raise ValueError(f"{name} exceeds input byte limit")
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise ValueError(f"{name} must be valid UTF-8") from None
    if size > MAX_INPUT_BYTES:
        raise ValueError(f"{name} exceeds input byte limit")
    return size


def validate_request(prompt: str, system: str | None, max_new_tokens: int) -> None:
    size = _text(prompt, "prompt")
    if system is not None:
        size += _text(system, "system")
    if size > MAX_INPUT_BYTES:
        raise ValueError("combined prompt and system exceed input byte limit")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens < CONTEXT_LENGTH:
        raise ValueError("max_new_tokens must be an integer in [1,255]")


class EditionRuntime:
    """One session that accepts sequential local requests; it is not a server or a sandbox.

    It checks the eight pinned files before loading and after.
    For DPO, the CH39 loader also checks the SFT weight, to prove the lineage chain.
    We repeat the fingerprint of the weights in memory and the file fingerprints before/after the request; a cost
    that is on purpose, for teaching, not a high-performance service path.
    """
    def __init__(self, stage: str, *, root: str | Path = ROOT):
        self._stage = _stage(stage)
        self._root = Path(root).resolve()
        self._lock = Lock()
        verify_frozen_files(self._root)
        # the deferred import allows checking the files and trying the tools without PyTorch.
        from .ch39_train import load_ch39_base, load_ch39_aligned
        from .cached_inference_engine import CachedInferenceEngine
        from .sampling import SamplingConfig

        if self._stage == "base":
            model, tokenizer, meta = load_ch39_base(root=self._root)
        else:
            model, tokenizer, meta = load_ch39_aligned(self._stage, root=self._root)
        self._model, self._tokenizer = model, tokenizer
        self._config = model.config
        self._sampling = SamplingConfig(temperature=0.0)
        model.eval()
        self._engine = CachedInferenceEngine(
            model, tokenizer, tokenizer_path=self._root / TOKENIZER_PATH
        )
        expected = {
            "stage": self._stage,
            "checkpoint_sha256": FROZEN_FILES[CHECKPOINT_PATHS[self._stage]],
            "model_sha256": MODEL_DIGESTS[self._stage],
            "tokenizer_sha256": TOKENIZER_SHA,
            "parameters": PARAMETERS,
        }
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError("CH40 loaded checkpoint metadata mismatch")
        self._check_identity()

    def _check_identity(self) -> None:
        import torch
        from .sft_checkpoint import model_digest

        verify_frozen_files(self._root)
        m, cfg = self._model, self._model.config
        if (
            cfg != self._config or cfg.context_length != CONTEXT_LENGTH
            or cfg.vocab_size != VOCAB_SIZE
            or model_digest(m) != MODEL_DIGESTS[self._stage]
            or sum(p.numel() for p in m.parameters()) != PARAMETERS
            or m.lm_head_weight is not m.token_embedding.weight
            or any(module.training for module in m.modules())
            or any(p.device.type != "cpu" or p.dtype != torch.float32
                   or p.grad is not None for p in m.parameters())
            or m.backend != "sdpa_math"
        ):
            raise ValueError("CH40 resident model identity or execution contract changed")

    def metadata(self) -> dict:
        return {
            "stage": self._stage,
            "checkpoint_sha256": FROZEN_FILES[CHECKPOINT_PATHS[self._stage]],
            "model_sha256": MODEL_DIGESTS[self._stage],
            "tokenizer_sha256": TOKENIZER_SHA,
            "context_length": CONTEXT_LENGTH,
            "vocab_size": VOCAB_SIZE,
            "parameters": PARAMETERS,
            "runtime": "CPU/FP32, greedy, fixed seed",
            "prompt_format": "CH24 chat template (optional system, user, assistant header)",
            "quality_status": "educational_not_promoted",
            "quality_warning_ar": QUALITY_WARNING_AR,
            "tool_execution": False,
        }

    def generate(self, prompt: str, *, system: str | None = None,
                 max_new_tokens: int = 24) -> dict:
        """One request with no shared history, no change to the parameters and no tool execution."""
        validate_request(prompt, system, max_new_tokens)
        with self._lock:
            self._check_identity()
            messages = ((Message("system", system),) if system is not None else ()) + (
                Message("user", prompt),
            )
            ids = encode_prompt(self._tokenizer, messages, max_tokens=CONTEXT_LENGTH).ids
            if len(ids) + max_new_tokens > CONTEXT_LENGTH:
                raise ValueError("prompt plus requested completion exceeds context; no truncation")
            try:
                r = self._engine.generate_ids(
                    ids, sampling=self._sampling,
                    max_new_tokens=max_new_tokens, seed=SEED
                )
                # checking the stored KV counters, not the process's peak memory.
                p, n = len(ids), len(r.generated_ids)
                c = self._config
                per_position = 2 * c.n_layers * c.n_kv_heads * c.head_dim * 4
                if (
                    r.prompt_ids != ids or r.ids != ids + r.generated_ids
                    or not 1 <= n <= max_new_tokens
                    or r.forward_calls != n or r.prefill_calls != 1
                    or r.decode_calls != n - 1 or r.prefill_token_positions != p
                    or r.decode_token_positions != n - 1
                    or r.forward_token_positions != p + n - 1
                    or r.peak_cache_bytes != per_position * (p + n - 1)
                ):
                    raise ValueError("CH40 KV accounting or result contract mismatch")
                return {
                    **self.metadata(),
                    "messages": [asdict(m) for m in messages],
                    "seed": SEED,
                    "max_new_tokens": max_new_tokens,
                    "result": asdict(r),
                }
            finally:
                self._check_identity()


def authored_tool_demo() -> dict:
    """Fixed examples written by the host, entirely independent of any model/user request."""
    policy = ToolPolicy(frozenset({"add"}))
    examples = (
        ("allowed_add", '{"v":1,"type":"call","tool":"add","args":{"a":3,"b":4}}'),
        ("denied_mul", '{"v":1,"type":"call","tool":"mul","args":{"a":3,"b":4}}'),
        ("duplicate_key", '{"v":1,"v":1,"type":"call","tool":"add","args":{"a":3,"b":4}}'),
        ("bool_operand", '{"v":1,"type":"call","tool":"add","args":{"a":true,"b":4}}'),
    )
    rows = []
    for name, envelope in examples:
        row = {"case": name, "host_authored_input": envelope}
        try:
            call = parse_envelope(envelope)
            if type(call) is not Call:
                raise ValueError("expected explicitly authored tool call")
            row["result"] = execute_call(call, policy).to_dict()
            row["outcome"] = "executed"
        except ProtocolError as exc:
            row.update(outcome="rejected", code=exc.code)
        rows.append(row)
    return {
        "scope": "CH35 deterministic host-only examples; no model, no automatic tools",
        "allowed_tools": sorted(policy.allowed_tools),
        "model_outputs_consumed": 0,
        "model_selected_actions": 0,
        "executed_count": sum(row["outcome"] == "executed" for row in rows),
        "cases": rows,
    }
