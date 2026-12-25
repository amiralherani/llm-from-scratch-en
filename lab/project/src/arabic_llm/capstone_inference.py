"""CH37: a text completion path from the new smoke model, using the CH30/31 and CH36 ENGINES.

It is not a chat assistant: the input is BOS + BPE(text), with no user/assistant header, because the model
has not yet gone through SFT. The trusted source for the configuration is the CH37 data, not the checkpoint itself.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

from .cached_inference_engine import CachedInferenceEngine
from .inference_engine import InferenceEngine
from .sampling import SamplingConfig
from .serving_protocol import ServingRequest
from .serving_worker import WorkerRequestError
from .sft_checkpoint import model_digest

if TYPE_CHECKING:
    from .packed_decoder import PackedDecoderLM
    from .tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_NAME = "smoke_terminal.ckpt"
MANIFEST_NAME = "run_manifest.json"
BOUND_FILES = (
    "tokenizer.json", "model_config.json", "data_manifest.json", CHECKPOINT_NAME,
    "training_report.json", "request_plan.json",
)
MANIFEST_FORMAT = "arabic_llm.capstone_smoke_bundle.ch37.v1"
PROMPT_FORMAT = "BOS + byte_bpe(text); no EOS or chat role headers"
SAMPLE_SEED = 3703
GREEDY = SamplingConfig(temperature=0.0)


def file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def configure_cpu_runtime() -> None:
    """We feed the same loading/training setup into each separate process."""
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)


def frame_continuation(tokenizer: ByteBPETokenizer, prompt: str) -> tuple[int, ...]:
    if type(prompt) is not str or not prompt.strip():
        raise ValueError("nonblank text continuation prompt required")
    ids = tuple(tokenizer.encode(prompt, add_bos=True, add_eos=False))
    require(ids and ids[0] == tokenizer.BOS_ID and
            all(type(i) is int and 0 <= i < tokenizer.vocab_size
                and i not in tokenizer.SPECIAL_IDS for i in ids[1:]),
            "invalid continuation prompt framing")
    return ids


def _guard(model: PackedDecoderLM, expected_model_sha: str) -> None:
    require(model_digest(model) == expected_model_sha and
            all(not m.training for m in model.modules()) and
            all(p.device.type == "cpu" and p.dtype == torch.float32
                and p.grad is None for p in model.parameters()) and
            model.lm_head_weight is model.token_embedding.weight,
            "smoke model changed or not in CPU FP32 eval mode")


def cached_payload(engine: CachedInferenceEngine, request: ServingRequest,
                   model_sha: str, checkpoint_sha: str) -> dict:
    """A strict rejection before forward; the counters stay those of the real CH31 run."""
    if type(request) is not ServingRequest:
        raise TypeError("expected validated ServingRequest")
    prompt = frame_continuation(engine.tokenizer, request.prompt)
    c = engine.model.config
    if len(prompt) + request.max_new_tokens > c.context_length:
        raise WorkerRequestError("context_limit",
                                 "Prompt plus requested tokens exceeds context")
    result = engine.generate_ids(prompt, sampling=GREEDY,
                                 max_new_tokens=request.max_new_tokens,
                                 seed=SAMPLE_SEED)
    n, p = len(result.generated_ids), len(prompt)
    cache_bytes_per_position = 2 * c.n_layers * c.n_kv_heads * c.head_dim * 4
    require(1 <= n <= request.max_new_tokens and p+n <= c.context_length
            and result.forward_calls == n
            and result.prefill_calls == 1 and result.decode_calls == n-1
            and result.prefill_token_positions == p
            and result.decode_token_positions == n-1
            and result.forward_token_positions == p+n-1
            and result.peak_cache_bytes == cache_bytes_per_position*(p+n-1),
            "CH31 return violates serving accounting")
    return {
        "prompt_framing": PROMPT_FORMAT,
        "generated_ids": list(result.generated_ids), "text": result.text,
        "utf8_valid": result.utf8_valid, "stop_reason": result.stop_reason,
        "prompt_tokens": p, "generated_tokens": n,
        "forward_calls": result.forward_calls,
        "forward_token_positions": result.forward_token_positions,
        "prefill_calls": result.prefill_calls, "decode_calls": result.decode_calls,
        "prefill_token_positions": result.prefill_token_positions,
        "decode_token_positions": result.decode_token_positions,
        "peak_cache_bytes": result.peak_cache_bytes,
        "model_sha256": model_sha, "checkpoint_sha256": checkpoint_sha,
    }


class CapstoneBackend:
    """A process that owns one model, with no tools or instructions to choose a weight from the request."""
    def __init__(self, model: PackedDecoderLM, tokenizer: ByteBPETokenizer,
                 tokenizer_path: Path, model_sha: str, checkpoint_sha: str):
        self.model = model
        self.model_sha = model_sha
        self.checkpoint_sha = checkpoint_sha
        _guard(model, model_sha)
        self.engine = CachedInferenceEngine(model, tokenizer, tokenizer_path=tokenizer_path)

    def __call__(self, request: ServingRequest) -> dict:
        _guard(self.model, self.model_sha)
        try:
            return cached_payload(self.engine, request, self.model_sha, self.checkpoint_sha)
        finally:
            _guard(self.model, self.model_sha)


def verify_manifest(bundle: str | Path) -> dict:
    """Tests the identity of the local files; it is not a signature or a guarantee of secure origin."""
    bundle = Path(bundle)
    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))
    require(type(manifest) is dict and set(manifest) == {
        "format", "config_sha256", "model_sha256", "checkpoint_sha256",
        "binding", "files",
    } and manifest["format"] == MANIFEST_FORMAT, "invalid CH37 run manifest")
    require(set(manifest["files"]) == set(BOUND_FILES), "bundle file set changed")
    for name in BOUND_FILES:
        require(file_sha(bundle/name) == manifest["files"][name],
                f"CH37 bundle checksum mismatch: {name}")
    require(manifest["checkpoint_sha256"] == manifest["files"][CHECKPOINT_NAME],
            "checkpoint digest mismatch in manifest")
    return manifest


def make_capstone_backend(bundle: str | Path, root: str | Path = ROOT) -> CapstoneBackend:
    """A spawn factory: preparing the data and the link again, then a new restore (no training)."""
    from .capstone_data import prepare_capstone_data
    from .capstone_train import build_plan, restore_smoke

    configure_cpu_runtime()
    bundle = Path(bundle)
    manifest = verify_manifest(bundle)
    with TemporaryDirectory(prefix="ch37_worker_rebind_") as work:
        rebuilt = prepare_capstone_data(Path(work), root=Path(root))
        plan = build_plan(rebuilt)
        require(rebuilt.config_sha256 == manifest["config_sha256"]
                and plan.binding.to_dict() == manifest["binding"],
                "independently rebuilt training binding mismatch")
        for name in ("tokenizer.json", "model_config.json", "data_manifest.json"):
            require((Path(work)/name).read_bytes() == (bundle/name).read_bytes(),
                    f"rebuilt artifact differs: {name}")
        restored = restore_smoke(plan, bundle/CHECKPOINT_NAME,
                                 expected_sha256=manifest["checkpoint_sha256"])
        model = restored.engine.model
        expected = manifest["model_sha256"]
        _guard(model, expected)
        # we load the tokenizer file from the package after the check, not from the expired temporary path.
        tokenizer = model.config.validate_tokenizer(bundle/"tokenizer.json")
        return CapstoneBackend(model, tokenizer, bundle/"tokenizer.json",
                               expected, manifest["checkpoint_sha256"])


def _find_length(tokenizer, target: int, context: int) -> str:
    # fixed synthetic samples, not drawn from the train/val/test texts.
    for char in ("~", "@", "%", "Z", "#"):
        for count in range(1, context*4+1):
            text = char*count
            p = len(frame_continuation(tokenizer, text))
            if p == target:
                return text
            if p > target:
                break
    raise ValueError("could not construct length fixture")


def build_request_plan(prepared) -> list[dict]:
    """Before training, lock the two texts' cases, the context budget and the repetition."""
    tok, cfg = prepared.tokenizer, prepared.profile
    g = prepared.cfg["generation"]
    cap = cfg.context_length
    require(1 <= g["max_new_tokens"] <= 64, "generation budget")
    exact = _find_length(tok, cap-1, cap)
    too_long = _find_length(tok, cap+1, cap)
    rows = [
        ("smoke-ar", "ar", g["prompts"]["ar"], g["max_new_tokens"], "ok"),
        ("smoke-en", "en", g["prompts"]["en"], g["max_new_tokens"], "ok"),
        ("boundary-exact", "synthetic", exact, 1, "ok"),
        ("reject-reserve", "synthetic", exact, 2, "context_limit"),
        ("reject-length", "synthetic", too_long, 1, "context_limit"),
        ("repeat-ar", "ar", g["prompts"]["ar"], g["max_new_tokens"], "ok"),
    ]
    plan = []
    for rid, lang, text, max_new, expect in rows:
        request = ServingRequest(rid, text, max_new)
        ids = frame_continuation(tok, text)
        require(("ok" if len(ids)+max_new <= cap else "context_limit") == expect,
                "request fixture status does not match budget")
        plan.append({"request": request.to_dict(), "language": lang,
                     "prompt_ids": list(ids), "expected_status": expect})
    return plan


@torch.inference_mode()
def full_logits(model: PackedDecoderLM, ids: tuple[int, ...]) -> torch.Tensor:
    x = torch.tensor([ids], dtype=torch.long, device="cpu")
    result = model(x, segment_ids=torch.zeros_like(x),
                   position_ids=torch.arange(x.shape[1], dtype=torch.long)[None, :],
                   valid_mask=torch.ones_like(x, dtype=torch.bool))
    require(result.shape == (1, len(ids), model.config.vocab_size)
            and result.dtype == torch.float32 and torch.isfinite(result).all().item(),
            "full-prefix shape or numeric contract")
    return result


def tensor_sha(t: torch.Tensor) -> str:
    return sha256(bytes(t.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()


def verify_restore_and_cache(trained, restored, prepared, requests: list[dict],
                             checkpoint_sha: str) -> dict:
    """A real comparison: the direct output before/after reload, then CH30 against CH31."""
    tok = prepared.tokenizer
    digest = model_digest(trained)
    _guard(trained, digest)
    _guard(restored, digest)
    original = InferenceEngine(trained, tok, tokenizer_path=prepared.tokenizer_path)
    reloaded = InferenceEngine(restored, tok, tokenizer_path=prepared.tokenizer_path)
    cache = CachedInferenceEngine(restored, tok, tokenizer_path=prepared.tokenizer_path)
    records = []
    for row in requests:
        if row["expected_status"] != "ok":
            continue
        req = ServingRequest(**row["request"])
        ids = tuple(row["prompt_ids"])
        # we check every position in [1,P,V], not the argmax number alone.
        a, b = full_logits(trained, ids), full_logits(restored, ids)
        require(torch.equal(a, b), "reload changed logits")
        pre = original.generate_ids(ids, sampling=GREEDY, max_new_tokens=req.max_new_tokens,
                                    seed=SAMPLE_SEED)
        post = reloaded.generate_ids(ids, sampling=GREEDY, max_new_tokens=req.max_new_tokens,
                                     seed=SAMPLE_SEED)
        require(pre == post, "reload changed full-prefix generation")
        payload = cached_payload(cache, req, digest, checkpoint_sha)
        require(payload["generated_ids"] == list(post.generated_ids)
                and payload["text"] == post.text and payload["utf8_valid"] == post.utf8_valid
                and payload["stop_reason"] == post.stop_reason,
                "cached and full-prefix generation differ")
        require(post.forward_calls == len(post.generated_ids) and
                post.forward_token_positions ==
                sum(len(ids)+i for i in range(len(post.generated_ids))),
                "full-prefix accounting mismatch")
        records.append({
            "request_id": req.request_id, "logits_shape": list(a.shape),
            "logits_sha256_before_reload": tensor_sha(a),
            "logits_sha256_after_reload": tensor_sha(b),
            "max_abs_logit_difference": float((a-b).abs().max().item()),
            "reload_exact_logits": True, "reload_exact_generation": True,
            "cached_matches_full": True,
            "full_prefix_forward_positions": post.forward_token_positions,
            "full_prefix_forward_calls": post.forward_calls,
            "cached": payload,
        })
    _guard(trained, digest)
    _guard(restored, digest)
    return {
        "model_sha256": digest, "checkpoint_sha256": checkpoint_sha,
        "prompt_framing": PROMPT_FORMAT, "records": records,
        "exact_reload_logit_cases": len(records),
        "exact_reload_generation_cases": len(records),
        "cached_full_prefix_equal_cases": len(records),
        "greedy_decisions": sum(r["cached"]["generated_tokens"] for r in records),
        "full_prefix_positions": sum(r["full_prefix_forward_positions"] for r in records),
        "cached_positions": sum(r["cached"]["forward_token_positions"] for r in records),
        "status": "PASS",
    }
