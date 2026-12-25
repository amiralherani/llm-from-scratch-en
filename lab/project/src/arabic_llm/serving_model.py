"""CH36: a restricted inference worker, with no tools and no weight updates.

The CH24 template from one user message. The small greedy loop reuses the KVCache
from CH31 and sample_token from CH30, and adds an independent forward timing for each stage.
This path is not a production service or an evaluation of the model's quality.
"""
from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

from .serving_protocol import ServingRequest
from .serving_worker import WorkerRequestError

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA256 = "b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5"
MODEL_SHA256 = "a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5"
TOKENIZER_PATH = ROOT / "artifacts/tokenizer_ch02.json"
CONTEXT_LENGTH = 128
VOCAB_SIZE = 768
PARAMETER_COUNT = 147776
KV_BYTES_PER_POSITION = 512
GENERATION_SEED = 202636


def frame_prompt(tokenizer, prompt: str) -> tuple[int, ...]:
    """We count the cost including BOS, the headers, EOS and the open assistant header.

    The upper limit here covers the protocol's byte limit; we need the full count
    to reject a context overflow before any forward, not by cutting the message.
    """
    from .chat_template import Message, encode_prompt
    return encode_prompt(tokenizer, (Message("user", prompt),),
                         max_tokens=8192).ids


class FrozenModelBackend:
    """This object belongs only to the worker process; it is not shared between threads."""

    def __init__(self, model, tokenizer, guard):
        self.model = model
        self.tokenizer = tokenizer
        self.guard = guard
        self.guard(self.model, MODEL_SHA256)
        cfg = self.model.config
        if (cfg.context_length != CONTEXT_LENGTH or cfg.vocab_size != VOCAB_SIZE
                or tokenizer.vocab_size != VOCAB_SIZE
                or sum(p.numel() for p in model.parameters()) != PARAMETER_COUNT):
            raise ValueError("CH36 frozen model profile mismatch")

    def __call__(self, request: ServingRequest) -> dict:
        from .packed_generation import _validate_model_tokenizer
        import torch

        # the guard covers no grad and all the units staying in eval.
        self.guard(self.model, MODEL_SHA256)
        if type(request) is not ServingRequest:
            raise TypeError("expected validated ServingRequest")
        if (self.model.config.binding_mode != "frozen"
                or _validate_model_tokenizer(self.model, self.tokenizer,
                                             TOKENIZER_PATH) != torch.float32):
            raise ValueError("CH36 frozen CPU float32 binding mismatch")
        start = perf_counter()
        prompt = frame_prompt(self.tokenizer, request.prompt)
        tokenization_s = perf_counter() - start
        # the user's request is not silently reduced even if EOS is expected early.
        if len(prompt) + request.max_new_tokens > CONTEXT_LENGTH:
            raise WorkerRequestError("context_limit",
                                     "Prompt plus requested tokens exceeds context")
        try:
            result = self._generate(prompt, request.max_new_tokens)
            result["tokenization_s"] = tokenization_s
            return result
        finally:
            self.guard(self.model, MODEL_SHA256)

    def _generate(self, prompt: tuple[int, ...], max_new_tokens: int) -> dict:
        import torch
        from .kv_cache import KVCache
        from .packed_generation import _decode
        from .sampling import SamplingConfig, sample_token

        tokenizer = self.tokenizer
        bos, pad, eos = tokenizer.BOS_ID, tokenizer.PAD_ID, tokenizer.EOS_ID
        if not (prompt and prompt[0] == bos and
                all(0 <= i < VOCAB_SIZE and i not in (bos, pad) for i in prompt[1:])
                and 1 <= max_new_tokens <= 64
                and len(prompt) + max_new_tokens <= CONTEXT_LENGTH):
            raise ValueError("invalid framed generation budget")
        cfg = SamplingConfig(temperature=0.0)
        rng = torch.Generator(device="cpu").manual_seed(GENERATION_SEED)
        ids = list(prompt)
        cache = KVCache(self.model)
        prefill_s = decode_s = 0.0
        prefill_calls = decode_calls = prefill_positions = decode_positions = peak_cache_bytes = 0

        try:
            with torch.inference_mode():
                for step in range(max_new_tokens):
                    chunk = prompt if step == 0 else (ids[-1],)
                    x = torch.tensor([chunk], dtype=torch.long, device="cpu")
                    started = perf_counter()
                    logits = cache.forward(x)
                    elapsed = perf_counter() - started
                    if (logits.shape != (1, len(chunk), VOCAB_SIZE)
                            or logits.dtype != torch.float32
                            or logits.device.type != "cpu"
                            or logits.layout != torch.strided
                            or cache.length != len(ids)):
                        raise RuntimeError("cached step violates shape contract")
                    if step == 0:
                        prefill_s += elapsed
                        prefill_calls += 1
                        prefill_positions += x.numel()
                    else:
                        decode_s += elapsed
                        decode_calls += 1
                        decode_positions += x.numel()
                    peak_cache_bytes = max(peak_cache_bytes, cache.nbytes)
                    token = sample_token(logits[0, -1], cfg, generator=rng,
                                         pad_id=pad, bos_id=bos)
                    if type(token) is not int or not 0 <= token < VOCAB_SIZE or token in (pad, bos):
                        raise RuntimeError("sampler violates token contract")
                    ids.append(token)
                    if token == eos:
                        break
        finally:
            # each request is an independent history, even on an exception.
            cache.reset()

        generated = tuple(ids[len(prompt):])
        n, p = len(generated), len(prompt)
        if not (n > 0 and prefill_calls == 1 and decode_calls == n - 1
                and prefill_positions == p and decode_positions == n - 1
                and peak_cache_bytes == KV_BYTES_PER_POSITION * (p + n - 1)):
            raise RuntimeError("CH36 invalid KV accounting")
        if generated[-1] == eos:
            stop = "eos"
        elif len(ids) == CONTEXT_LENGTH:
            stop = "context_limit"
        else:
            stop = "max_new_tokens"
        text, utf8_valid = _decode(tokenizer, generated)
        # we do not return the request's text or IDs to the client, nor the weight file's path.
        return {
            "text": text, "utf8_valid": utf8_valid, "stop_reason": stop,
            "generated_ids": list(generated), "prompt_tokens": p, "generated_tokens": n,
            "forward_calls": prefill_calls + decode_calls,
            "forward_token_positions": prefill_positions + decode_positions,
            "prefill_calls": prefill_calls, "decode_calls": decode_calls,
            "prefill_token_positions": prefill_positions,
            "decode_token_positions": decode_positions,
            "peak_cache_bytes": peak_cache_bytes,
            # we measure cache.forward only, without tokenizing, sampling or IPC.
            "prefill_s": prefill_s, "decode_s": decode_s,
            "model_sha256": MODEL_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
        }


def make_model_backend() -> FrozenModelBackend:
    """A spawn factory without parameters that chooses the documented historical path, not the client's path."""
    # we do not load torch in the parent process just for importing the module or parsing JSON.
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_ch35
    import run_ch27
    if (Path(run_ch35.__file__).resolve() != ROOT / "scripts/run_ch35.py"
            or Path(run_ch27.__file__).resolve() != ROOT / "scripts/run_ch27.py"):
        raise RuntimeError("unexpected lineage loader")
    cfg = run_ch35.load_config()
    model, info, tokenizer = run_ch35.prepare_model(cfg)
    if (info["checkpoint_sha256"] != CHECKPOINT_SHA256
            or info["model_sha256_before"] != MODEL_SHA256
            or cfg["model"]["kv_bytes_per_position"] != KV_BYTES_PER_POSITION):
        raise RuntimeError("CH36 frozen lineage mismatch")
    return FrozenModelBackend(model, tokenizer, run_ch27.guard_model)
