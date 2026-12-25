"""CH38: measuring the resources of synthetic steps only; no corpus and no saved weight."""
from __future__ import annotations
import argparse
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter
import random
import torch
from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_budget import parameter_counts, fp32_static_bytes
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_data import chunk_content_ids, pack_segments, collate_packed_rows
from arabic_llm.packed_decoder import PackedDecoderLM

def run(profile: str, length: int, threads: int, updates: int) -> dict:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = dict(profile=profile, binding_mode="design_only")
    cfg.update(dict(vocab_size=8192, context_length=1024, d_model=384, n_layers=8,
                    n_q_heads=6, n_kv_heads=2, head_dim=64, ffn_hidden_dim=1024)
               if profile == "reference" else
               dict(vocab_size=1024, context_length=256, d_model=128, n_layers=4,
                    n_q_heads=4, n_kv_heads=2, head_dim=32, ffn_hidden_dim=384))
    c = ModelConfig(**cfg)
    rng = random.Random(3800)
    segs = [chunk_content_ids(f"synthetic-{i}", [rng.randrange(3, c.vocab_size)
                for _ in range(length-1)], vocab_size=c.vocab_size, chunk_length=length,
                split="train")[0] for i in range(4)]
    def batch(pair):
        rows = pack_segments(pair, context_length=length, pack=False)
        return collate_packed_rows(rows, vocab_size=c.vocab_size,
                                   max_context=c.context_length)
    window = (batch(segs[:2]), batch(segs[2:]))
    model = PackedDecoderLM(c, seed=3800, dtype=torch.float32, device="cpu", backend="sdpa_math")
    engine = AccumulationEngine(model, ReferenceAdamW(model.parameters(), lr=.001),
                               WarmupCosineSchedule(updates, 0, .001, .0001),
                               accumulation_steps=2, max_grad_norm=1.)
    durations = []
    for _ in range(updates):
        start = perf_counter()
        w = engine.train_window(window)
        durations.append(perf_counter()-start)
        if w.skipped:
            raise ValueError(w.skip_reason)
    return {"profile": c.to_dict(), "parameters": parameter_counts(c)["total"],
            "static_fp32_bytes": fp32_static_bytes(c), "threads": threads,
            "microbatch_shape": list(window[0].input_ids.shape),
            "microbatches_per_update": 2, "targets_per_update": 4*length,
            "synthetic_updates": updates, "seconds_per_update": durations,
            "mean_seconds_after_first": sum(durations[1:])/max(1,len(durations)-1),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "platform": platform.platform(), "torch": torch.__version__,
            "cpu_capability": os.environ.get("ATEN_CPU_CAPABILITY"),
            "scope": "synthetic timing only; no corpus inspected, no checkpoint, not full context benchmark",
            "status": "PASS"}

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--profile", choices=("reference","practical"), required=True)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    result=run(a.profile,a.length,a.threads,a.updates)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(result,sort_keys=True))
