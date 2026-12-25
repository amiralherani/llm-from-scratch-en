"""An independent CPU measurement: the first group in order in each category, in both languages."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import statistics
import time
import torch
import run_ch34 as core
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.evaluation_data import load_evaluation_data
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest

WARMUPS, REPEATS = 3, 9
CATEGORIES = ("math", "reading", "boundary")

def benchmark(output):
    if output.exists():
        raise FileExistsError(output)
    cfg = core.load_config()
    data = load_evaluation_data(core.ROOT)
    models, metadata, tokenizer = core.prepare_models(cfg)
    prompts, texts = core.encode_plans(cfg, tokenizer, data)
    core.require(core.digest({"prompt_ids": prompts, "text_ids": texts})
                 == cfg["token_plan_sha256"], "plan mismatch")
    groups = [min(r.group_id for r in data.tasks if r.category == cat) for cat in CATEGORIES]
    records = sorted((r for r in data.tasks if r.group_id in groups), key=lambda r:r.id)
    core.require(len(records)==6, "expected first bilingual group from each category")
    engines = {n: CachedInferenceEngine(m, tokenizer, tokenizer_path=core.path(cfg,"tokenizer"))
               for n,m in models.items()}
    names = list(engines)
    def run(n):
        return [engines[n].generate_chat(
            rec.messages, sampling=SamplingConfig(temperature=0.0),
            max_new_tokens=cfg["generation"]["max_new_tokens"],
            seed=core.rollout_seed(cfg,rec.id,0)) for rec in records]
    def signature(results):
        return [(list(x.prompt_ids),list(x.generated_ids),x.stop_reason,x.utf8_valid) for x in results]
    refs = {n:run(n) for n in names}
    saved = {n:signature(r) for n,r in refs.items()}
    for n, results in refs.items():
        core.require([x.prompt_ids for x in results]==[prompts[r.id] for r in records],"prompt mismatch")
    times={n:[] for n in names}
    for i in range(WARMUPS+REPEATS):
        for n in names[i%len(names):]+names[:i%len(names)]:
            start=time.perf_counter_ns()
            result=run(n)
            elapsed=(time.perf_counter_ns()-start)/1e6
            core.require(signature(result)==saved[n],"greedy replay mismatch")
            if i>=WARMUPS: times[n].append(elapsed)
    for n,m in models.items():
        core.require(model_digest(m)==cfg["model_sha256"][n],"weights changed")
    try:
        cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                 if l.startswith("model name"))
    except (StopIteration,OSError):
        cpu=platform.processor() or platform.machine()
    result={"chapter":34,"status":"PASS","config_sha256":core.CONFIG_SHA256,
      "manifest_sha256":data.manifest_sha256,"request_ids":[r.id for r in records],
      "selection":"min group_id per category, both languages; fixed before inference",
      "environment":{"cpu":cpu,"torch":str(torch.__version__),"python":platform.python_version(),
                     "threads":torch.get_num_threads(),"dtype":"float32","device":"cpu"},
      "protocol":{"warmups_excluded":WARMUPS,"repeats":REPEATS,"rotating_order":True,
                  "requests_per_batch":6,"loading_excluded":True,
                  "clock":"perf_counter_ns","includes":"chat encoding, fresh KV, generation and decode"},
      "methods":{},"limitations":["Shared host; times not deterministic.",
        "Identical prompts but potentially different lengths; no causal kernel speedup claim.",
        "Dequantized INT8/INT4 execute FP32. KV bytes exclude allocator, weights, intermediates.",
        "No GPU/serving benchmark; no quality scores or selection."]}
    for n in names:
        r=refs[n]; t=times[n]
        generated=sum(len(x.generated_ids) for x in r)
        median=statistics.median(t)
        result["methods"][n]={"duration_ms_samples":t,"median_ms":median,"min_ms":min(t),
                              "max_ms":max(t),"generated_tokens":generated,
                              "tokens_per_second_at_median":generated/(median/1000),
                              "forward_calls":sum(x.forward_calls for x in r),
                              "forward_token_positions":sum(x.forward_token_positions for x in r),
                              "peak_stored_kv_bytes":max(x.peak_cache_bytes for x in r),
                              "runtime_parameter_bytes":metadata[n]["runtime_parameter_bytes"],
                              "signature_sha256":sha256(json.dumps(saved[n],sort_keys=True).encode()).hexdigest()}
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False); f.write("\n")
    print("PASS benchmark", {n:round(v["median_ms"],3) for n,v in result["methods"].items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    benchmark(p.parse_args().output)
