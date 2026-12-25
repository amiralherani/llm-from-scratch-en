"""Separate CPU wall-clock benchmark: same eight frozen greedy val requests."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import time
import torch
import run_ch30
import run_ch32
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.quantized_checkpoint import load_quantized_checkpoint
from arabic_llm.sampling import SamplingConfig
from arabic_llm.speculative_engine import SpeculativeInferenceEngine
from arabic_llm.sft_checkpoint import model_digest

ROOT = Path(__file__).resolve().parents[1]
DRAFT_SHA = "d5fbaee845d8cab2b72ccb8ce29cf6c1bc7b66ff8fad7ab92f84925c61644e2c"
DRAFT_MODEL_SHA = "3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7"
WARMUP, REPEATS, GAMMA = 3, 9, 4

def require(ok, why):
    if not ok: raise ValueError(why)

def benchmark(output):
    if output.exists(): raise FileExistsError(output)
    run_ch32.load_config()
    cfg=run_ch30.load_config()
    target,tokenizer,_,records,prompts=run_ch30.prepare(cfg)
    tok_path=run_ch30.path(cfg,"tokenizer")
    draft_path=ROOT/"artifacts/ch32_int4.ckpt"
    require(sha256(draft_path.read_bytes()).hexdigest()==DRAFT_SHA,"draft file")
    draft,_=load_quantized_checkpoint(draft_path,model_config=target.config,bits=4,group_size=32,
        source_checkpoint_sha256=cfg["references"]["grpo_checkpoint"]["sha256"],
        source_model_sha256=cfg["model_sha256"],tokenizer_path=tok_path)
    def check_weights():
        require(model_digest(target)==cfg["model_sha256"] and model_digest(draft)==DRAFT_MODEL_SHA,"model digest")
    check_weights()
    engines={"sequential":CachedInferenceEngine(target,tokenizer,tokenizer_path=tok_path),
             "speculative":SpeculativeInferenceEngine(target,draft,tokenizer,tokenizer_path=tok_path)}
    def run(name):
        kwargs=dict(sampling=SamplingConfig(temperature=0.0),max_new_tokens=cfg["max_new_tokens"])
        if name=="speculative": kwargs["gamma"]=GAMMA
        return [engines[name].generate_chat(r.messages,seed=run_ch30.ch27.rollout_seed(cfg,r.id,0),
                                            **kwargs) for r in records]
    def signature(results):
        return [(r.prompt_ids,r.generated_ids,r.stop_reason) for r in results]
    a,b=run("sequential"),run("speculative")
    want=signature(a)
    require(want==signature(b),"greedy outputs differ")
    for _ in range(WARMUP):
        for name in engines: require(signature(run(name))==want,"warmup parity")
    times={"sequential":[],"speculative":[]}
    for i in range(REPEATS):
        for name in (list(engines) if i%2==0 else list(engines)[::-1]):
            start=time.perf_counter_ns()
            results=run(name)
            times[name].append((time.perf_counter_ns()-start)/1e6)
            require(signature(results)==want,"measured output parity")
    m1,m2=(statistics.median(times[k]) for k in engines)
    check_weights()
    try:
        cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    except (OSError,StopIteration):
        cpu=platform.processor() or platform.machine()
    report={"chapter":33,"status":"PASS","scope":"8 frozen val greedy chat requests serial, same generated IDs; models already loaded; includes cache creation, prompt encoding and generation, excludes model loading.",
        "environment":{"cpu":cpu,"python":platform.python_version(),"torch":str(torch.__version__),
                       "threads":torch.get_num_threads(),"device":"cpu","dtype":"float32","clock":"perf_counter_ns"},
        "protocol":{"gamma":GAMMA,"warmups_per_path":WARMUP,"repeats_per_path":REPEATS,"alternating_order":True,
                    "matched_requests":len(records),"generated_tokens":sum(len(r.generated_ids) for r in a)},
        "work":{"baseline_target_calls":sum(r.forward_calls for r in a),
                "baseline_target_positions":sum(r.forward_token_positions for r in a),
                "spec_target_calls":sum(r.target_forward_calls for r in b),
                "spec_target_positions":sum(r.target_forward_token_positions for r in b),
                "spec_draft_calls":sum(r.draft_forward_calls for r in b),
                "spec_draft_positions":sum(r.draft_forward_token_positions for r in b)},
        "timing":{"sequential_ms_samples":times["sequential"],"speculative_ms_samples":times["speculative"],
                  "sequential_median_ms":m1,"speculative_median_ms":m2,"sequential_over_speculative":m1/m2,
                  "sequential_min_ms":min(times["sequential"]),"sequential_max_ms":max(times["sequential"]),
                  "speculative_min_ms":min(times["speculative"]),"speculative_max_ms":max(times["speculative"])},
        "target_model_sha256":cfg["model_sha256"],"draft_model_sha256":DRAFT_MODEL_SHA,
        "model_updates":0,"new_test_evaluations":0,
        "limitations":["Shared CPU host, no isolation; time not byte reproducible.",
                       "Draft same geometry and FP32 runtime as target; no integer kernel.",
                       "Very short outputs; no GPU or production throughput claim."]}
    output.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(f"PASS 8 matched greedy prompts: sequential {m1:.3f}ms, speculative {m2:.3f}ms, ratio {m1/m2:.3f}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    benchmark(p.parse_args().output)
