"""CH32 — frozen symmetric groupwise weight quantization and val inference."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import torch

import run_ch31 as ch31
import run_ch30 as ch30
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.kv_cache import KVCache
from arabic_llm.quantized_checkpoint import save_quantized_checkpoint, load_quantized_checkpoint
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/inference/ch32.json"
CONFIG_SHA256 = "415d00e46284292318d2c24f61f4a402fc6111ebf7b4799e34334185ef55a742"
FILES = ("ch32_report.json", "ch32_rollouts.jsonl", "ch32_summary.csv",
         "ch32_int8.ckpt", "ch32_int4.ckpt")
INHERITED = ch31.ROW_FIELDS - {"oracle_max_abs_logit_error", "oracle_max_scaled_logit_error", "oracle_logits_compared"}
TRACE_FIELDS = {"trace_full_calls","trace_full_positions","trace_cached_calls","trace_cached_positions",
                "trace_logits_compared","trace_rows_compared","trace_top1_matches","trace_error_sse",
                "trace_max_abs_error","cache_max_abs_error","cache_max_scaled_error"}
ROW_FIELDS = INHERITED | TRACE_FIELDS | {"variant", "same_generated_ids", "same_stop_reason", "same_reward"}
KEY = lambda row: (row["mode"], row["id"], row["sample_index"])


def load_config():
    require(sha256(CONFIG.read_bytes()).hexdigest()==CONFIG_SHA256, "CH32 config SHA-256 mismatch")
    cfg=json.loads(CONFIG.read_bytes())
    for k,v in cfg["references"].items():
        p=ROOT/v["path"]
        require(p.resolve().is_relative_to(ROOT.resolve()) and file_meta(p)["sha256"]==v["sha256"],
                f"CH32 frozen reference {k}")
    prior,original,_=ch31.load_config()
    prior_report=json.loads((ROOT/cfg["references"]["ch31_report"]["path"]).read_bytes())
    require(cfg["references"]["ch31_config"]["sha256"]==ch31.CONFIG_SHA256
            and prior_report["config"]==prior and prior_report["config_sha256"]==ch31.CONFIG_SHA256
            and prior_report["chapter"]==31 and prior_report["status"]=="PASS"
            and prior_report["model"]["model_sha256_after"]==cfg["model_sha256"]
            and prior_report["historical_parity"]["all_exact"], "CH32 inherited CH31 identity")
    for k in ("device","dtype","threads","split","prompt_count","max_new_tokens","seed","model","model_sha256","modes","handoff"):
        require(cfg[k]==prior[k],f"CH32 inherited {k}")
    require(cfg["variants"]==[{"name":"int8","bits":8,"group_size":32},{"name":"int4","bits":4,"group_size":32}]
            and cfg["budget"]==dict(new_rollouts=336,rollouts_per_variant=168,fixed_traces_per_variant=168,
                                     model_updates=0,test_model_evaluations=0),"CH32 predeclared bit widths/budget")
    require(prior_report["artifacts"]=={"ch31_rollouts.jsonl":file_meta(ROOT/cfg["references"]["ch31_rollouts"]["path"]),
                                        "ch31_summary.csv":file_meta(ROOT/cfg["references"]["ch31_summary"]["path"])},
            "CH32 CH31 artifact binding")
    return cfg,prior,original,prior_report


def weight_errors(source, reconstructed):
    """The deviation of each tensor once, with the tied output head not repeated."""
    a,b=source.state_dict(),reconstructed.state_dict()
    require(a.keys()==b.keys(),"CH32 reconstructed keys")
    table=[]
    for name,x in a.items():
        y=b[name]
        require(x.shape==y.shape and x.dtype==y.dtype==torch.float32
                and x.device.type==y.device.type=="cpu","CH32 reconstructed weight geometry")
        delta=(y.double()-x.double()).abs()
        sse=float(delta.square().sum())
        n=x.numel()
        row={"name":name,"shape":list(x.shape),"parameters":n,"quantized":x.ndim==2,
             "max_abs_error":float(delta.max()),"squared_error_sum":sse,"rmse":math.sqrt(sse/n)}
        require(math.isfinite(sse) and (row["quantized"] or sse==0),"CH32 passthrough unchanged")
        table.append(row)
    n=sum(r["parameters"] for r in table)
    sse=math.fsum(r["squared_error_sum"] for r in table)
    return {"parameters":n,"max_abs_error":max(r["max_abs_error"] for r in table),
            "squared_error_sum":sse,"rmse":math.sqrt(sse/n),"tensors":table}


def full_logits(model, ids):
    return model(ids,segment_ids=torch.zeros_like(ids), position_ids=torch.arange(ids.shape[1],dtype=torch.long).unsqueeze(0),
                 valid_mask=torch.ones_like(ids,dtype=torch.bool))


@torch.inference_mode()
def fixed_trace(source, reconstructed, historical, cfg):
    """Same historical tokens for both models; dynamic generated differences do not branch this comparison."""
    ids=historical["prompt_ids"]+historical["generated_ids"]
    p,n=len(historical["prompt_ids"]),len(historical["generated_ids"])
    require(p>0 and n>0,"CH32 trace must predict at least one token")
    cache=KVCache(reconstructed)
    atol,rtol=cfg["oracle"]["cache_atol"],cfg["oracle"]["cache_rtol"]
    start=0
    sse_parts=[]
    result={k:0 for k in TRACE_FIELDS}
    for i in range(n):
        end=p+i
        prefix=torch.tensor([ids[:end]],dtype=torch.long)
        base=full_logits(source,prefix)[:,start:end,:]
        qfull=full_logits(reconstructed,prefix)[:,start:end,:]
        cached=cache.forward(prefix[:,start:end].contiguous())
        shape=(1,end-start,cfg["model"]["vocab_size"])
        require(base.shape==qfull.shape==cached.shape==shape and base.dtype==qfull.dtype==cached.dtype==torch.float32
                and all(torch.isfinite(x).all().item() for x in (base,qfull,cached)),"CH32 fixed trace geometry and finiteness")
        err=(qfull.double()-base.double()).abs()
        cache_err=(cached.double()-qfull.double()).abs()
        scaled=cache_err/(atol+rtol*qfull.double().abs())
        result["trace_full_calls"]+=1  # each of baseline and reconstructed full paths
        result["trace_full_positions"]+=end
        result["trace_cached_calls"]+=1
        result["trace_cached_positions"]+=end-start
        result["trace_rows_compared"]+=end-start
        result["trace_logits_compared"]+=err.numel()
        # Raw row argmax, not a constrained sampler or correctness metric.
        result["trace_top1_matches"]+=int((base.argmax(-1)==qfull.argmax(-1)).sum())
        sse_parts.append(float(err.square().sum()))
        result["trace_max_abs_error"]=max(result["trace_max_abs_error"],float(err.max()))
        result["cache_max_abs_error"]=max(result["cache_max_abs_error"],float(cache_err.max()))
        result["cache_max_scaled_error"]=max(result["cache_max_scaled_error"],float(scaled.max()))
        require(result["cache_max_scaled_error"]<=1,"CH32 quantized cache parity")
        require(cache.length==end and cache.nbytes==end*ch31.memory_bytes_per_position(cfg),"CH32 live FP32 cache")
        start=end
    result["trace_error_sse"]=math.fsum(sse_parts)
    require(math.isfinite(result["trace_error_sse"]),"CH32 finite logit SSE")
    cache.reset()
    require(cache.length==cache.nbytes==0,"CH32 trace reset")
    want=ch31.expected_work(p,n,ch31.memory_bytes_per_position(cfg))
    require(result["trace_full_calls"]==result["trace_cached_calls"]==n
            and result["trace_full_positions"]==want["full_prefix_token_positions"]
            and result["trace_cached_positions"]==result["trace_rows_compared"]==want["forward_token_positions"]
            and result["trace_logits_compared"]==want["forward_token_positions"]*cfg["model"]["vocab_size"],
            "CH32 actual trace coverage")
    return result


def aggregate(rows):
    require(rows,"CH32 nonempty row group")
    sums=("forward_calls","forward_token_positions","full_prefix_token_positions",
          "prefill_token_positions","decode_token_positions","trace_full_calls","trace_full_positions",
          "trace_cached_calls","trace_cached_positions","trace_logits_compared","trace_rows_compared",
          "trace_top1_matches","same_generated_ids","same_stop_reason","same_reward")
    totals={k:sum(r[k] for r in rows) for k in sums}
    maxima=("peak_cache_bytes","trace_max_abs_error","cache_max_abs_error","cache_max_scaled_error")
    totals.update({k:max(r[k] for r in rows) for k in maxima})
    totals["trace_error_sse"]=math.fsum(r["trace_error_sse"] for r in rows)
    totals["trace_rmse"]=math.sqrt(totals["trace_error_sse"]/totals["trace_logits_compared"])
    totals["trace_top1_agreement"]=totals["trace_top1_matches"]/totals["trace_rows_compared"]
    return totals


def summary_rows(rows,cfg):
    result=[]
    for variant in cfg["variants"]:
        sub=[r for r in rows if r["variant"]==variant["name"]]
        for row in ch30.summary_rows(sub,cfg):
            mode_rows=[r for r in sub if r["mode"]==row["mode"]]
            result.append({"variant":variant["name"],**row,**aggregate(mode_rows)})
    return result


def run_variant(variant,source,tokenizer,records,prompts,old,cfg,output):
    name=variant["name"]
    path=output/f"ch32_{name}.ckpt"
    kwargs=dict(bits=variant["bits"],group_size=variant["group_size"],
                source_checkpoint_sha256=cfg["references"]["grpo_checkpoint"]["sha256"],
                source_model_sha256=cfg["model_sha256"])
    saved=save_quantized_checkpoint(path,source,**kwargs)
    recon,loaded=load_quantized_checkpoint(path,model_config=source.config,
                                    tokenizer_path=ROOT/cfg["references"]["tokenizer"]["path"],**kwargs)
    require(saved==loaded,"CH32 metadata write/read")
    recon.requires_grad_(False)
    recon.eval()
    expect=loaded["reconstructed_model_sha256"]
    ch30.ch27.guard_model(recon,expect)
    require(recon is not source and recon.lm_head_weight is recon.token_embedding.weight
            and all(a.data_ptr()!=b.data_ptr() for a,b in zip(source.parameters(),recon.parameters())),
            "CH32 independent tied reconstructed model")
    checkpoint_before=file_meta(path)
    runtime_bytes=sum(p.numel()*p.element_size() for p in recon.parameters())
    weights=weight_errors(source,recon)
    require(runtime_bytes==loaded["stats"]["original_fp32_bytes"]==cfg["model"]["parameters"]*4,
            "CH32 runtime FP32 weights bytes")
    engine=CachedInferenceEngine(recon,tokenizer,tokenizer_path=ROOT/cfg["references"]["tokenizer"]["path"])
    rows=[]
    for mode in cfg["modes"]:
        rows.extend(ch31.probe_mode(cfg,mode,engine,tokenizer,records,prompts))
    require(set(map(KEY,rows))==set(map(KEY,old)) and len(rows)==len(old)==cfg["budget"]["rollouts_per_variant"],
            "CH32 dynamic rollout coverage")
    for row,historical in zip(rows,old):
        require(KEY(row)==KEY(historical),"CH32 paired historical order")
        require(all(row[k]==historical[k] for k in ("prompt_ids","seed","method","temperature","top_k","top_p","id","group_id","split","expected")),
                "CH32 paired prompt/mode contract")
        row.update(variant=name,same_generated_ids=row["generated_ids"]==historical["generated_ids"],
                   same_stop_reason=row["stop_reason"]==historical["stop_reason"],
                   same_reward=row["reward"]==historical["reward"])
        row.update(fixed_trace(source,recon,historical,cfg))
        require(set(row)==ROW_FIELDS,"CH32 output row schema")
    ch30.ch27.guard_model(recon,expect)
    require(file_meta(path)==checkpoint_before,"CH32 packed file unchanged")
    stats=aggregate(rows)
    report={"variant":name,"bits":variant["bits"],"group_size":variant["group_size"],"checkpoint":checkpoint_before,
            "metadata":loaded,"runtime_fp32_parameter_bytes":runtime_bytes,
            "source_checkpoint_file_ratio":file_meta(ROOT/cfg["references"]["grpo_checkpoint"]["path"])["bytes"]/checkpoint_before["bytes"],
            "weight_error":weights,"rollouts":len(rows),"correct":sum(r["reward"] for r in rows),"aggregate":stats}
    print(f'CH32 {name}: payload={loaded["stats"]["payload_bytes"]}, file={checkpoint_before["bytes"]}; same IDs={stats["same_generated_ids"]}/168, correct={report["correct"]}/168; trace RMSE={stats["trace_rmse"]:.9g}; top1={stats["trace_top1_agreement"]:.6%}; cache max scaled={stats["cache_max_scaled_error"]:.9g}',flush=True)
    return rows,report


def execute(output):
    output=Path(output)
    require(not any((output/f).exists() for f in FILES),"CH32 outputs already exist; use fresh directory")
    cfg,prior,original,prior_report=load_config()
    source,tokenizer,meta,records,prompts=ch30.prepare(original)
    expect=cfg["model_sha256"]
    ch30.ch27.guard_model(source,expect)
    rng_before,py_before=torch.get_rng_state().clone(),random.getstate()
    checkpoint_before=file_meta(ROOT/cfg["references"]["grpo_checkpoint"]["path"])
    old=[json.loads(s) for s in (ROOT/cfg["references"]["ch31_rollouts"]["path"]).read_text(encoding="utf-8").splitlines()]
    require(len(old)==len(set(map(KEY,old)))==168 and all(r["split"]=="val" for r in old),"CH32 frozen historical trajectories")
    require(digest(prompts)==prior_report["data"]["prompt_plan_sha256"] and len(prompts)==cfg["prompt_count"],"CH32 held prompts")
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    variants={}
    for v in cfg["variants"]:
        new,report=run_variant(v,source,tokenizer,records,prompts,old,cfg,output)
        rows.extend(new)
        variants[v["name"]]=report
    ch30.ch27.guard_model(source,expect)
    require(checkpoint_before==file_meta(ROOT/cfg["references"]["grpo_checkpoint"]["path"]),"CH32 original checkpoint unchanged")
    require(torch.equal(rng_before,torch.get_rng_state()) and py_before==random.getstate(),"CH32 global RNG unchanged")
    require(len(rows)==cfg["budget"]["new_rollouts"],"CH32 total new rollout count")
    summaries=summary_rows(rows,cfg)
    ch30.ch27.write_rollouts(output/"ch32_rollouts.jsonl",rows)
    write_csv(output/"ch32_summary.csv",summaries)
    report={"chapter":32,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
            "environment":prior_report["environment"],"source_model":prior_report["model"],"data":prior_report["data"],
            "source_checkpoint_unchanged":True,"torch_rng_unchanged":True,"python_rng_unchanged":True,
            "original_model_sha256_after":model_digest(source),"variants":variants,"summaries":summaries,
            "budget":{"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,
                      "baseline_rollouts_reused":len(old),"generation_forward_calls":sum(r["forward_calls"] for r in rows),
                      "generation_forward_positions":sum(r["forward_token_positions"] for r in rows),
                      "fixed_trace_baseline_full_calls":sum(r["trace_full_calls"] for r in rows),
                      "fixed_trace_baseline_full_positions":sum(r["trace_full_positions"] for r in rows),
                      "fixed_trace_quantized_full_calls":sum(r["trace_full_calls"] for r in rows),
                      "fixed_trace_quantized_full_positions":sum(r["trace_full_positions"] for r in rows),
                      "fixed_trace_quantized_cached_calls":sum(r["trace_cached_calls"] for r in rows),
                      "fixed_trace_quantized_cached_positions":sum(r["trace_cached_positions"] for r in rows),
                      "fixed_trace_logit_comparisons":sum(r["trace_logits_compared"] for r in rows)},
            "limitations":["Only weight storage compressed; both variants reconstruct full FP32 weights and run FP32 kernels and FP32 KV cache. Neither integer inference speedup nor lower runtime RAM established.",
                           "Fixed CH31 val only (8 prompts, 4 bilingual groups); no model updates, test evaluation, new capability claim or variant selection.",
                           "Trace compares raw logits at identical historical prefixes; top1 counts not correctness or sampled-token equality; dynamic sampling has separate comparisons.",
                           "Full-path counts for the fixed trace are incurred independently by baseline and each compared variant. Measurements are not runtime latency.",
                           "Payload compression includes UINT8 codes, actual INT4 packed nibbles, FP32 scales, padding and preserved FP32 norms. Container overhead reported separately."],
            "artifacts":{f:file_meta(output/f) for f in FILES[1:]}}
    write_json(output/FILES[0],report)
    print(f"PASS CH32 {len(rows)} actual new val rollouts; original model/checkpoint unchanged; no new test or updates",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=parser.parse_args()
    execute(args.output_dir)

if __name__=="__main__":
    main()
