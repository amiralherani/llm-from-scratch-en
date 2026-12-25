"""CH31 independent stdlib audit; checks raw rows and arithmetic, not tensors."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import audit_ch30 as ch30
from audit_ch22 import ROOT, csv_rows, load, meta, require, sha, verify_meta
from audit_ch24 import read_jsonl
from audit_ch25 import eq

CONFIG=ROOT/"configs/inference/ch31.json"
CONFIG_SHA="d1f50f7322f597f9d65a29ba43b2c5ff635710630daf82ec3d3b6ac3ffca1ea4"
EXTRA={"full_prefix_token_positions","prefill_token_positions","decode_token_positions",
       "peak_cache_bytes","oracle_max_abs_logit_error","oracle_max_scaled_logit_error","oracle_logits_compared"}
ROW31=ch30.ROW30|EXTRA

def check_protocol(cfg):
    eq(sha(CONFIG.read_bytes()),CONFIG_SHA,"fixed protocol")
    eq([cfg[k] for k in ("chapter","version","format","device","dtype","threads")],
       [31,1,"arabic_llm.kv_cache_experiment","cpu","float32",1],"protocol identity")
    eq(cfg["budget"],dict(rollouts=168,historical_parity=168,model_updates=0,test_model_evaluations=0,
                          oracle_transcripts=168),"fixed budget")
    eq(cfg["model"],dict(context_length=128,vocab_size=768,parameters=147776,n_layers=2,n_q_heads=4,
                         n_kv_heads=2,head_dim=16,dtype_bytes=4),"fixed model geometry")
    eq([cfg["oracle"]["atol"],cfg["oracle"]["rtol"]],[3e-5,1e-5],"fixed tolerance")
    ch30.refs_checked(cfg["references"])
    prior=load(ROOT/cfg["references"]["ch30_config"]["path"])
    for k in ("split","modes","prompt_count","max_new_tokens","seed","threads","device","model_sha256","handoff"):
        eq(cfg[k],prior[k],f"inherited {k}")
    # the previous chapter's auditor rebuilds the raw weights, the val prompts, the rewards and the seeds.
    old_audit=ch30.audit(ROOT/"artifacts")
    eq(old_audit["status"],"PASS","CH30 independent audit")
    old_report=load(ROOT/cfg["references"]["ch30_report"]["path"])
    eq(old_report["config"],prior,"prior config binding")
    return prior,old_report,old_audit

def validate_rows(rows,old,cfg):
    eq(len(rows),len(old),"coverage")
    cols=ch30.ROW30-{"forward_token_positions"}
    c=cfg["model"]
    b=2*c["n_layers"]*c["n_kv_heads"]*c["head_dim"]*c["dtype_bytes"]
    for row,pre in zip(rows,old):
        eq(set(row),ROW31,"row schema")
        eq(set(pre),ch30.ROW30,"inherited row schema")
        eq({k:row[k] for k in cols},{k:pre[k] for k in cols},"historical row semantics")
        p,n=len(row["prompt_ids"]),len(row["generated_ids"])
        pf=p if n else 0
        dc=max(n-1,0)
        full=n*p+n*(n-1)//2
        eq(row["forward_calls"],n,"forward calls")
        eq(row["full_prefix_token_positions"],full,"full input positions")
        eq(pre["forward_token_positions"],full,"prior positions")
        eq(row["forward_token_positions"],pf+dc,"cached positions")
        eq(row["prefill_token_positions"],pf,"prefill positions")
        eq(row["decode_token_positions"],dc,"decode positions")
        eq(row["peak_cache_bytes"],b*(pf+dc),"compact live cache bytes")
        eq(row["oracle_logits_compared"],(pf+dc)*c["vocab_size"],"numerical oracle coverage")
        for k in ("oracle_max_abs_logit_error","oracle_max_scaled_logit_error"):
            require(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0,"finite reported oracle max")
        require(row["oracle_max_scaled_logit_error"]<=1,"reported scaled logit tolerance")
        if row["oracle_max_abs_logit_error"]==0:
            eq(row["oracle_max_scaled_logit_error"],0.0,"zero absolute/scaled")
    return {"checked_rows":len(rows),"matched_rows":len(rows),"all_exact":True,
            "except":"forward_token_positions; changed by design and preserved as full_prefix_token_positions"}

def stats(rows,cfg):
    lengths=[(len(r["prompt_ids"]),len(r["generated_ids"])) for r in rows]
    calls=sum(n for p,n in lengths)
    full=sum(n*p+n*(n-1)//2 for p,n in lengths)
    prefill=sum(p for p,n in lengths if n)
    decode=sum(max(n-1,0) for p,n in lengths)
    cached=prefill+decode
    peak=max((p+n-1 if n else 0) for p,n in lengths)*512
    return dict(forward_calls=calls,forward_token_positions=cached,full_prefix_token_positions=full,
                prefill_token_positions=prefill,decode_token_positions=decode,peak_cache_bytes=peak,
                oracle_logits_compared=cached*cfg["model"]["vocab_size"],
                oracle_max_abs_logit_error=max(r["oracle_max_abs_logit_error"] for r in rows),
                oracle_max_scaled_logit_error=max(r["oracle_max_scaled_logit_error"] for r in rows))

def summaries(rows,old_modes,cfg):
    result=[]
    # CH30 audit reconstructed old mode statistics; row semantics match exactly.
    for old in old_modes:
        subset=[r for r in rows if r["mode"]==old["mode"]]
        current={**old,**stats(subset,cfg)}
        current["forward_token_positions_per_completion"]=current["forward_token_positions"]/len(subset)
        current["positions_saved"]=current["full_prefix_token_positions"]-current["forward_token_positions"]
        current["full_to_cached_input_position_ratio"]=current["full_prefix_token_positions"]/current["forward_token_positions"]
        result.append(current)
    return result

def audit(artifacts):
    cfg=load(CONFIG)
    _,old,old_audit=check_protocol(cfg)
    report=load(artifacts/"ch31_report.json")
    eq(report["chapter"],31,"chapter")
    eq(report["status"],"PASS","status")
    eq(report["config"],cfg,"config")
    eq(report["config_sha256"],CONFIG_SHA,"config hash")
    for key in ("model","data","handoff","environment","reward_fixtures"):
        eq(report[key],old[key],f"retained {key}")
    eq(set(report["artifacts"]),{"ch31_rollouts.jsonl","ch31_summary.csv"},"artifact inventory")
    for name,want in report["artifacts"].items():
        verify_meta(artifacts/name,want)
    rows=read_jsonl(artifacts/"ch31_rollouts.jsonl")
    prev=read_jsonl(ROOT/cfg["references"]["ch30_rollouts"]["path"])
    parity=validate_rows(rows,prev,cfg)
    eq(report["historical_parity"],parity,"reported historical parity")
    summary=stats(rows,cfg)
    budget={"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,
            **{k:v for k,v in summary.items() if not k.startswith("oracle_")},
            "positions_saved":summary["full_prefix_token_positions"]-summary["forward_token_positions"],
            "full_to_cached_input_position_ratio":summary["full_prefix_token_positions"]/summary["forward_token_positions"]}
    eq(report["budget"],budget,"budget and work counters")
    oracle={"transcripts":len(rows),"all_within_tolerance":True,"atol":3e-5,"rtol":1e-5,
            **{k:v for k,v in summary.items() if k.startswith("oracle_")},
            "full_forward_calls":summary["forward_calls"],"full_forward_token_positions":summary["full_prefix_token_positions"],
            "cached_forward_calls":summary["forward_calls"],"cached_forward_token_positions":summary["forward_token_positions"]}
    eq(report["oracle"],oracle,"reported oracle coverage and max diagnostics")
    eq(report["cache"],{"bytes_per_position_per_batch_row":512,"max_context_cache_bytes_batch_1":65536},"cache geometry")
    modes=summaries(rows,old_audit["summaries"],cfg)
    eq(report["summaries"],modes,"reported summaries")
    eq(csv_rows(artifacts/"ch31_summary.csv"),modes,"CSV summaries")
    return {"chapter":31,"status":"PASS","config_sha256":CONFIG_SHA,"report":meta(artifacts/"ch31_report.json"),
            "audited_artifacts":report["artifacts"],"source_reference_count":len(cfg["references"]),
            "raw_checkpoint":old_audit["raw_checkpoint"],"validation_prompts_rebuilt":8,
            "test_tokenizations_by_audit":0,"model_forwards_by_audit":0,
            "historical_parity":parity,"budget":budget,"oracle":oracle,"summaries":modes,
            "scope_limitations":["Standard-library audit validates inherited raw checkpoint, val rows, seeds, rewards, file hashes and independently computed work/cache counts.",
                "Oracle max errors are reported measurements; audit cross-checks coverage, finite values, thresholds and aggregation, not logits themselves.",
                "No latency, allocator peak memory, generalization or reasoning claim from counters."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=audit(args.artifacts)
    out=args.output or args.artifacts/"ch31_independent_audit.json"
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS independent CH31 audit:",result["budget"]["rollouts"],"exact val rows;",result["budget"]["forward_token_positions"],"cached positions")
    print("SHA-256",sha(out.read_bytes()))

if __name__=="__main__":
    main()
