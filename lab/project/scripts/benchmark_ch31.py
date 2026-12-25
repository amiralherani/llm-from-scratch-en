"""CH31: a separate, non-deterministic timing of the forward path only; fixed parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch

import run_ch30 as previous
from arabic_llm.kv_cache import KVCache
from arabic_llm.sft_checkpoint import model_digest

PROMPT_LENGTHS = (16, 64, 112)
STEPS = 8
WARMUP = 3
REPEATS = 9
ATOL = 3e-5
RTOL = 1e-5


@torch.inference_mode()
def full_forward(model, ids):
    return model(ids, segment_ids=torch.zeros_like(ids),
                 position_ids=torch.arange(ids.shape[1], dtype=torch.long).unsqueeze(0),
                 valid_mask=torch.ones_like(ids, dtype=torch.bool))


def full_work(model, ids, p):
    for i in range(STEPS):
        full_forward(model, ids[:, :p+i])


def cache_work(model, ids, p):
    cache = KVCache(model)
    cache.forward(ids[:, :p])
    for i in range(1, STEPS):
        cache.forward(ids[:, p+i-1:p+i])
    return cache.length, cache.nbytes


def checked_parity(model, ids, p):
    cache = KVCache(model)
    max_abs = 0.0
    for i in range(STEPS):
        x = ids[:, :p] if i == 0 else ids[:, p+i-1:p+i]
        got = cache.forward(x)
        ref = full_forward(model, ids[:, :p+i])[:, -x.shape[1]:, :]
        torch.testing.assert_close(got, ref, atol=ATOL, rtol=RTOL)
        max_abs = max(max_abs, float((got-ref).abs().max()))
    return max_abs, cache.length, cache.nbytes


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def benchmark(output):
    if output.exists():
        raise FileExistsError(output)
    cfg = previous.load_config()
    model, tokenizer, meta, records, prompts = previous.prepare(cfg)
    model.eval()
    before = model_digest(model)
    rows = []
    for p in PROMPT_LENGTHS:
        # fixed synthetic tokens that are not from test, without decoding or sampling.
        ids = (torch.arange(p+STEPS-1).unsqueeze(0) * 13 + 17) % 128
        ids[0,0] = tokenizer.BOS_ID
        if (ids == tokenizer.PAD_ID).any():
            raise AssertionError("unexpected PAD")
        diff, length, cache_bytes = checked_parity(model, ids, p)
        full = lambda: full_work(model, ids, p)
        cached = lambda: cache_work(model, ids, p)
        for _ in range(WARMUP):
            full()
            cached()
        times = {"full": [], "cached": []}
        for r in range(REPEATS):
            pairs = (("full", full), ("cached", cached))
            for key, fn in (pairs if r % 2 == 0 else pairs[::-1]):
                start = time.perf_counter_ns()
                fn()
                times[key].append((time.perf_counter_ns()-start)/1e6)
        mf, mc = (statistics.median(times[k]) for k in ("full", "cached"))
        positions_full = STEPS*p+STEPS*(STEPS-1)//2
        positions_cached = p+STEPS-1
        assert length == positions_cached
        assert cache_bytes == 2*model.config.n_layers*model.config.n_kv_heads*model.config.head_dim*4*length
        rows.append({
            "prompt_tokens": p, "forward_calls_each": STEPS,
            "decode_calls_each": STEPS-1,
            "full_token_positions": positions_full,
            "cached_token_positions": positions_cached,
            "final_cache_length": length, "persistent_cache_tensor_bytes": cache_bytes,
            "max_abs_logit_error": diff,
            "full_ms_samples": times["full"], "cached_ms_samples": times["cached"],
            "full_ms_median": mf, "cached_ms_median": mc,
            "full_over_cached_median_ratio": mf/mc,
            "full_ms_min": min(times["full"]), "full_ms_max": max(times["full"]),
            "cached_ms_min": min(times["cached"]), "cached_ms_max": max(times["cached"]),
        })
        print(f"P={p}: full={mf:.3f} ms, cache={mc:.3f} ms, ratio={mf/mc:.3f}",flush=True)
    assert before == model_digest(model) == cfg["model_sha256"]
    report = {
        "chapter":31,"status":"PASS","scope":"Synthetic fixed-token replay, CPU FP32, batch=1; forward-only total prefill+7 decode calls; includes KVCache creation and internal validation; not end-to-end generation, no sampler, no test evaluation or training.",
        "environment":{"cpu":cpu_name(),"python":platform.python_version(),
                       "torch":str(torch.__version__),"threads":torch.get_num_threads(),
                       "device":"cpu","dtype":"float32","backend":model.backend,
                       "machine":platform.machine(),"clock":"perf_counter_ns"},
        "protocol":{"prompt_lengths":list(PROMPT_LENGTHS),"forward_calls":STEPS,"warmups_per_path":WARMUP,
                    "repeats_per_path":REPEATS,"alternating_order":True,"atol":ATOL,"rtol":RTOL},
        "model_sha256":before,"model_updates":0,"test_model_evaluations":0,"rows":rows,
        "limitations":["Actual wall-clock measurements are machine-specific and not byte-reproducible.",
                       "Cache bytes count stored K/V tensor payload only, not transient concatenation, SDPA workspace, Python allocator, RSS or model weights.",
                       "No GPU, throughput, service concurrency or production latency claims."],
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    benchmark(p.parse_args().output)
