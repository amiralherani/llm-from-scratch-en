"""CH31: frozen KV cache experiment."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import torch
import run_ch30 as ch30
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.kv_cache import KVCache
from arabic_llm.rlvr_reward import score_completion, run_reward_fixtures
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/inference/ch31.json"
CONFIG_SHA256 = "d1f50f7322f597f9d65a29ba43b2c5ff635710630daf82ec3d3b6ac3ffca1ea4"
FILES = ("ch31_report.json", "ch31_rollouts.jsonl", "ch31_summary.csv")
EXTRA = {"full_prefix_token_positions","prefill_token_positions","decode_token_positions",
         "peak_cache_bytes","oracle_max_abs_logit_error","oracle_max_scaled_logit_error","oracle_logits_compared"}
ROW_FIELDS = ch30.ROW_FIELDS | EXTRA

def path(cfg, key):
    return ROOT / cfg["references"][key]["path"]

def load_config():
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH31 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for key,ref in cfg["references"].items():
        require(path(cfg,key).resolve().is_relative_to(ROOT.resolve()), "CH31 confined reference")
        require(file_meta(path(cfg,key))["sha256"] == ref["sha256"], f"CH31 dependency: {key}")
    prior = ch30.load_config()
    require(cfg["references"]["ch30_config"]["sha256"] == ch30.CONFIG_SHA256, "CH31 protocol lineage")
    for key in ("split","modes","prompt_count","max_new_tokens","seed","threads","device","model_sha256","handoff"):
        require(cfg[key] == prior[key], f"CH31 inherited {key}")
    require(all(cfg["model"][k] == v for k,v in prior["model"].items()), "CH31 inherited geometry")
    require(cfg["budget"] == dict(rollouts=168,historical_parity=168,model_updates=0,
                                   test_model_evaluations=0,oracle_transcripts=168), "CH31 fixed budget")
    report = json.loads(path(cfg,"ch30_report").read_bytes())
    require(report["chapter"]==30 and report["status"]=="PASS" and report["config"]==prior
            and report["config_sha256"]==ch30.CONFIG_SHA256 and report["handoff"]==cfg["handoff"]
            and report["model"]["model_sha256_after"]==cfg["model_sha256"]
            and report["artifacts"]=={"ch30_rollouts.jsonl":file_meta(path(cfg,"ch30_rollouts")),
                                     "ch30_summary.csv":file_meta(path(cfg,"ch30_summary"))},
            "CH31 CH30 baseline binding")
    return cfg,prior,report

def memory_bytes_per_position(cfg):
    c=cfg["model"]
    return 2*c["n_layers"]*c["n_kv_heads"]*c["head_dim"]*c["dtype_bytes"]

def expected_work(p,n,bytes_per_position):
    prefill=p if n else 0
    decode=max(n-1,0)
    positions=prefill+decode
    return dict(forward_calls=n,forward_token_positions=positions,
                full_prefix_token_positions=n*p+n*(n-1)//2,
                prefill_token_positions=prefill,decode_token_positions=decode,
                peak_cache_bytes=positions*bytes_per_position)

def historical_parity(rows,old,expected):
    key=lambda r:(r["mode"],r["id"],r["sample_index"])
    a,b=ch30.index_unique(old,key),ch30.index_unique(rows,key)
    require(len(a)==len(b)==expected and a.keys()==b.keys(), "CH31 historical coverage")
    unchanged=ch30.ROW_FIELDS-{"forward_token_positions"}
    for k,row in b.items():
        require(set(row)==ROW_FIELDS and set(a[k])==ch30.ROW_FIELDS, "CH31 historical row schema")
        require(all(row[f]==a[k][f] for f in unchanged), f"CH31 historical output drift: {k}")
        require(row["full_prefix_token_positions"]==a[k]["forward_token_positions"],
                f"CH31 historical work drift: {k}")
    return {"checked_rows":expected,"matched_rows":expected,"all_exact":True,
            "except":"forward_token_positions; changed by design and preserved as full_prefix_token_positions"}

@torch.inference_mode()
def oracle_transcript(model,row,cfg):
    """Pinning the IDs: the logits of the new part against the tail of the full pass."""
    ids=row["prompt_ids"]+row["generated_ids"]
    p,n=len(row["prompt_ids"]),len(row["generated_ids"])
    cache=KVCache(model)
    atol,rtol=cfg["oracle"]["atol"],cfg["oracle"]["rtol"]
    max_abs=max_scaled=0.0
    compared=full_calls=full_positions=cached_calls=cached_positions=0
    start=0
    for i in range(n):
        end=p+i
        prefix=torch.tensor([ids[:end]],dtype=torch.long,device="cpu")
        full=model(prefix,segment_ids=torch.zeros_like(prefix),
                   position_ids=torch.arange(end,dtype=torch.long).unsqueeze(0),
                   valid_mask=torch.ones_like(prefix,dtype=torch.bool))
        full_calls+=1
        full_positions+=end
        chunk=prefix[:,start:end].contiguous()
        actual=cache.forward(chunk)
        cached_calls+=1
        cached_positions+=chunk.shape[1]
        require(actual.shape==(1,end-start,cfg["model"]["vocab_size"])
                and actual.dtype==full.dtype==torch.float32 and actual.device.type=="cpu",
                "CH31 oracle logit shape/dtype/device")
        expected=full[:,start:end,:]
        require(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item(),
                "CH31 finite logit contract")
        delta=(actual.double()-expected.double()).abs()
        scaled=delta/(atol+rtol*expected.double().abs())
        max_abs=max(max_abs,float(delta.max().item()))
        max_scaled=max(max_scaled,float(scaled.max().item()))
        require(max_scaled<=1.0, f"CH31 logits parity failed: {row['mode']} {row['id']} step {i}; scaled={max_scaled}")
        compared+=actual.numel()
        require(cache.length==end and cache.nbytes==end*memory_bytes_per_position(cfg),
                "CH31 oracle cache bytes accounting")
        start=end
    cache.reset()
    require(cache.length==0 and cache.nbytes==0, "CH31 oracle cache reset")
    work=expected_work(p,n,memory_bytes_per_position(cfg))
    require(full_calls==cached_calls==n and full_positions==work["full_prefix_token_positions"]
            and cached_positions==work["forward_token_positions"]
            and compared==cached_positions*cfg["model"]["vocab_size"], "CH31 oracle actual counts")
    return {"oracle_max_abs_logit_error":max_abs,"oracle_max_scaled_logit_error":max_scaled,
            "oracle_logits_compared":compared},{"full_forward_calls":full_calls,
            "full_forward_token_positions":full_positions,"cached_forward_calls":cached_calls,
            "cached_forward_token_positions":cached_positions}

def probe_mode(cfg,mode,engine,tokenizer,records,prompts):
    sampling=SamplingConfig(temperature=mode["temperature"],top_k=mode["top_k"],top_p=mode["top_p"])
    rows=[]
    for rec in records:
        for i in mode["sample_indices"]:
            seed=ch30.ch27.rollout_seed(cfg,rec.id,i)
            result=engine.generate_chat(rec.messages,sampling=sampling,max_new_tokens=cfg["max_new_tokens"],seed=seed)
            require(result.prompt_ids==prompts[rec.id] and result.ids==result.prompt_ids+result.generated_ids,
                    "CH31 prompt/completion framing")
            p,n=len(result.prompt_ids),len(result.generated_ids)
            want=expected_work(p,n,memory_bytes_per_position(cfg))
            # the engine's real counters, not a substitute calculation.
            actual={k:getattr(result,k) for k in want if k!="full_prefix_token_positions"}
            require(actual=={k:v for k,v in want.items() if k!="full_prefix_token_positions"},
                    "CH31 actual work counters")
            reward=score_completion(tokenizer,result.generated_ids,rec.spec,stop_reason=result.stop_reason)
            require(reward.expected==rec.expected and reward.reward in (0,1)
                    and reward.reason in ch30.ch27.REASONS and result.stop_reason in ch30.STOP_REASONS,
                    "CH31 reward contract")
            rows.append({"model":"grpo","split":"val","id":rec.id,"group_id":rec.group_id,
                "language":rec.language,"operation":rec.spec.operation,"operands":list(rec.spec.operands),
                "expected":rec.expected,"method":"greedy" if i==0 else "sample","sample_index":i,"seed":seed,
                "temperature":mode["temperature"],"top_k":mode["top_k"],"top_p":mode["top_p"],"mode":mode["name"],
                "prompt_ids":list(result.prompt_ids),"generated_ids":list(result.generated_ids),
                "stop_reason":result.stop_reason,"text":result.text,"utf8_valid":result.utf8_valid,
                "reward":reward.reward,"reason":reward.reason,"parsed":reward.parsed,
                **actual,"full_prefix_token_positions":want["full_prefix_token_positions"]})
    return rows

def work_summary(rows):
    summed=["forward_calls","forward_token_positions","full_prefix_token_positions",
            "prefill_token_positions","decode_token_positions","oracle_logits_compared"]
    return {**{k:sum(r[k] for r in rows) for k in summed},
            "peak_cache_bytes":max(r["peak_cache_bytes"] for r in rows),
            "oracle_max_abs_logit_error":max(r["oracle_max_abs_logit_error"] for r in rows),
            "oracle_max_scaled_logit_error":max(r["oracle_max_scaled_logit_error"] for r in rows)}

def summary_rows(rows,cfg):
    modes=ch30.summary_rows(rows,cfg)
    for row in modes:
        sub=[r for r in rows if r["mode"]==row["mode"]]
        row.update(work_summary(sub))
        row["positions_saved"]=row["full_prefix_token_positions"]-row["forward_token_positions"]
        row["full_to_cached_input_position_ratio"]=row["full_prefix_token_positions"]/row["forward_token_positions"]
    return modes

def execute(output):
    output=Path(output)
    require(not any((output/f).exists() for f in FILES),"CH31 outputs already exist; use fresh directory")
    cfg,prior_cfg,prior_report=load_config()
    model,tokenizer,meta,records,prompts=ch30.prepare(prior_cfg)
    expect=cfg["model_sha256"]
    ch30.ch27.guard_model(model,expect)
    for key in ("n_layers","n_q_heads","n_kv_heads","head_dim","vocab_size","context_length"):
        require(getattr(model.config,key)==cfg["model"][key],f"CH31 model geometry {key}")
    require(model.token_embedding.weight.dtype==torch.float32 and model.token_embedding.weight.device.type=="cpu",
            "CH31 dtype/device")
    rng_before,py_before=torch.get_rng_state().clone(),random.getstate()
    checkpoint_before=file_meta(path(cfg,"grpo_checkpoint"))
    engine=CachedInferenceEngine(model,tokenizer,tokenizer_path=path(cfg,"tokenizer"))
    fixtures=run_reward_fixtures()
    require(len(fixtures)>=24 and all(f["passed"] for f in fixtures),"CH31 reward fixtures")
    rows=[]
    for mode in cfg["modes"]:
        rows.extend(probe_mode(cfg,mode,engine,tokenizer,records,prompts))
    oracle_counts={"full_forward_calls":0,"full_forward_token_positions":0,
                   "cached_forward_calls":0,"cached_forward_token_positions":0}
    for row in rows:
        checks,counts=oracle_transcript(model,row,cfg)
        row.update(checks)
        for key,value in counts.items():
            oracle_counts[key]+=value
    old=[json.loads(line) for line in path(cfg,"ch30_rollouts").read_text(encoding="utf-8").splitlines()]
    parity=historical_parity(rows,old,cfg["budget"]["historical_parity"])
    projected=[{k:r[k] if k!="forward_token_positions" else r["full_prefix_token_positions"]
                for k in ch30.ROW_FIELDS} for r in rows]
    ch30.validate_coverage(projected,prior_cfg,prompts)
    require(torch.equal(rng_before,torch.get_rng_state()) and py_before==random.getstate(),"CH31 global RNG changed")
    ch30.ch27.guard_model(model,expect)
    require(checkpoint_before==file_meta(path(cfg,"grpo_checkpoint")),"CH31 checkpoint changed")
    stats=work_summary(rows)
    require(stats["full_prefix_token_positions"]==prior_report["budget"]["forward_token_positions"]
            and stats["forward_calls"]==prior_report["budget"]["forward_calls"],"CH31 baseline work")
    summaries=summary_rows(rows,cfg)
    model_meta={**meta,"model_sha256_after":model_digest(model),"python_rng_unchanged":True,
                "torch_rng_unchanged":True,"checkpoint_file_unchanged":True,"gradients_absent":True}
    require(model_meta==prior_report["model"],"CH31 lineage drift")
    data={"split":"val","prompt_count":len(prompts),"prompt_plan_sha256":digest(prompts),
          "max_prompt_tokens":max(map(len,prompts.values())),"train_tokens_encoded":0,"test_tokens_encoded":0}
    require(data==prior_report["data"],"CH31 data drift")
    report={"chapter":31,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
        "environment":{"torch":str(torch.__version__),"device":"cpu","dtype":"float32",
                       "threads":torch.get_num_threads(),"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
        "model":model_meta,"data":data,"handoff":cfg["handoff"],"historical_parity":parity,
        "reward_fixtures":fixtures,"summaries":summaries,
        "budget":{"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,
                  **{k:stats[k] for k in ("forward_calls","forward_token_positions","full_prefix_token_positions",
                                        "prefill_token_positions","decode_token_positions","peak_cache_bytes")},
                  "positions_saved":stats["full_prefix_token_positions"]-stats["forward_token_positions"],
                  "full_to_cached_input_position_ratio":stats["full_prefix_token_positions"]/stats["forward_token_positions"]},
        "oracle":{"transcripts":len(rows),"all_within_tolerance":True,"atol":cfg["oracle"]["atol"],"rtol":cfg["oracle"]["rtol"],
                  **{k:stats[k] for k in ("oracle_max_abs_logit_error","oracle_max_scaled_logit_error","oracle_logits_compared")},
                  **oracle_counts},
        "cache":{"bytes_per_position_per_batch_row":memory_bytes_per_position(cfg),
                 "max_context_cache_bytes_batch_1":cfg["model"]["context_length"]*memory_bytes_per_position(cfg)},
        "limitations":["Frozen val only, no tuning or new test generation; no new training or reasoning claim.",
            "Separate oracle counts are not generation-budget counts.",
            "Input positions and live K/V bytes are not wall time, FLOPs, allocator peak or total inference memory.",
            "CPU FP32, contiguous equal-length unpadded rows; no packed segments, sliding windows or persistent request cache."]}
    output.mkdir(parents=True,exist_ok=True)
    ch30.ch27.write_rollouts(output/FILES[1],rows)
    write_csv(output/FILES[2],summaries)
    report["artifacts"]={f:file_meta(output/f) for f in FILES[1:]}
    write_json(output/FILES[0],report)
    for row in summaries:
        print(f'{row["mode"]:23s}: {row["attempts"]} rollouts; {row["full_prefix_token_positions"]} -> {row["forward_token_positions"]} positions',flush=True)
    print(f'PASS CH31: {len(rows)}/168 exact transcripts; {stats["full_prefix_token_positions"]} -> {stats["forward_token_positions"]} positions; {stats["oracle_logits_compared"]} logits, max abs delta {stats["oracle_max_abs_logit_error"]:.9g}',flush=True)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=parser.parse_args()
    execute(args.output_dir)

if __name__=="__main__":
    main()
