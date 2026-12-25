"""CH30: an independent audit with the standard library, without torch or rerunning the model.

It rebuilds the val prompts only, recomputes the correctness of the answers from the raw IDs, and matches
the fingerprints, counts, tables and the work counters of the full pass. It is not an independent reference
for the model's probabilities or for the correctness of top-p selection (those are the numeric auditor's job).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_ch22 import ROOT, canonical, csv_rows, load, meta, require, sha, verify_meta
from audit_ch23 import independent_bpe
from audit_ch24 import make_frames, read_jsonl
from audit_ch25 import eq
from audit_ch27 import (
    DATA_SHA, FIELDS, ROW_FIELDS, REASONS, audit_fixtures,
    independent_messages, oracle, vocab_bytes,
)
from audit_ch28 import raw_reward, check_checkpoint

CONFIG = ROOT / "configs/inference/ch30.json"
CONFIG_SHA = "abd492b557c47effa085d8760445b706a427783987d7f892a41aca204becd9ce"
ROW30 = ROW_FIELDS | {"mode", "top_p", "forward_calls", "forward_token_positions"}
STOPS = ("eos", "context_limit", "max_new_tokens")
MODES = [
    ("greedy", 0.0, None, 1.0, [0]),
    ("full", 1.0, None, 1.0, [1,2,3,4]),
    ("temperature_0p7", 0.7, None, 1.0, [1,2,3,4]),
    ("top_k_20", 1.0, 20, 1.0, [1,2,3,4]),
    ("top_p_0p9", 1.0, None, 0.9, [1,2,3,4]),
    ("top_k_20_top_p_0p9", 1.0, 20, 0.9, [1,2,3,4]),
]


def refs_checked(refs):
    for name, ref in refs.items():
        source = ROOT / ref["path"]
        require(source.resolve().is_relative_to(ROOT.resolve()), "confined source")
        eq(sha(source.read_bytes()), ref["sha256"], "fixed source " + name)


def check_protocol(cfg):
    eq(sha(CONFIG.read_bytes()), CONFIG_SHA, "predeclared CH30 protocol")
    for k,v in (("chapter",30),("version",1),("format","arabic_llm.inference_engine"),
                ("split","val"),("prompt_count",8),("max_new_tokens",8),
                ("seed",202627),("device","cpu"),("threads",1)):
        eq(cfg[k],v,"protocol "+k)
    eq(cfg["model"], {"context_length":128,"vocab_size":768,"parameters":147776}, "geometry")
    eq(cfg["budget"], {"historical_parity":40,"model_updates":0,"rollouts":168,
                       "test_model_evaluations":0}, "fixed budget")
    eq(cfg["modes"], [dict(name=n, temperature=t, top_k=k, top_p=p, sample_indices=i)
                      for n,t,k,p,i in MODES], "fixed decoding variants")
    refs_checked(cfg["references"])
    prior = load(ROOT/cfg["references"]["ch29_config"]["path"])
    refs_checked(prior["references"])
    eq(cfg["model"], prior["model"], "inherited geometry")
    eq(cfg["seed"], prior["seed"], "inherited seeds")
    eq(cfg["handoff"], prior["handoff"], "fixed handoff")
    eq([cfg["handoff"]["model"],cfg["handoff"]["new_checkpoint"]],["grpo",False],"no new checkpoint")
    prior_report = load(ROOT/cfg["references"]["ch29_report"]["path"])
    eq(prior_report["config"],prior,"prior report/protocol")
    eq(prior_report["status"],"PASS","prior report pass")
    eq(prior_report["config_sha256"],cfg["references"]["ch29_config"]["sha256"],"prior protocol hash")
    eq(prior_report["handoff"],cfg["handoff"],"prior report handoff")
    verify_meta(ROOT/cfg["references"]["ch29_rollouts"]["path"],
                prior_report["artifacts"]["ch29_rollouts.jsonl"])
    return prior, prior_report


def audit_weights(cfg, prior, prior_report, report):
    # Reuse independent raw ZIP tensor checker; never call audit29 (encodes test).
    old_cfg = load(ROOT/prior["references"]["ch28_config"]["path"])
    old_report = load(ROOT/prior["references"]["ch28_report"]["path"])
    eq(old_report["config"],old_cfg,"CH28 config binding")
    eq(old_report["config_sha256"],prior["references"]["ch28_config"]["sha256"],"CH28 config SHA")
    stage = old_report["grpo"]
    parent = prior_report["models"]["bootstrap"]["model_sha256_after"]
    ckpath = ROOT/cfg["references"]["grpo_checkpoint"]["path"]
    checked = check_checkpoint(ckpath, stage["checkpoint"], old_cfg,
                               old_report["model"], "grpo", parent,
                               stage["attempted_updates"],stage["successful_updates"])
    eq(checked["model_sha256"],cfg["model_sha256"],"reconstructed weight digest")
    eq(checked["model_parameters"],cfg["model"]["parameters"],"model count")
    observed = report["model"]
    eq(observed,prior_report["models"]["grpo"],"retained CH29 model lineage and read-only flags")
    eq(observed["binding"],checked["binding"],"raw binding")
    eq(observed["checkpoint_sha256"],checked["sha256"],"checkpoint fingerprint")
    eq(observed["checkpoint_bytes"],checked["bytes"],"checkpoint bytes")
    for k in ("model_sha256_before","model_sha256_after"):
        eq(observed[k],checked["model_sha256"],k)
    for flag in ("frozen","eval_mode","gradients_absent","python_rng_unchanged",
                 "torch_rng_unchanged","checkpoint_file_unchanged"):
        eq(observed[flag],True,"reported "+flag)
    return checked


def val_prompts(cfg, prior_report):
    root = ROOT/"data/ch27"
    eq(sha((root/"manifest.json").read_bytes()),DATA_SHA,"original manifest")
    manifest = load(root/"manifest.json")
    # No train/test prompt tokenization. Their bytes may be checked as references.
    rows = read_jsonl(root/"val.jsonl")
    fp = sha(canonical(rows))
    eq(manifest["files"]["val"],{"sha256":sha((root/"val.jsonl").read_bytes()),"fingerprint":fp},"val bytes")
    eq(fp,prior_report["frozen_data"]["split_fingerprints"]["val"],"inherited val identity")
    eq(len(rows),8,"val records")
    encode = independent_bpe()
    ids, prompts, groups = {}, {}, defaultdict(list)
    for r in rows:
        eq(set(r),FIELDS,"dataset field contract")
        require(r["id"] not in ids,"unique dataset id")
        eq(r["expected"],oracle(r["operation"],r["operands"]),"independent arithmetic gold")
        eq(r["messages"],independent_messages(r["operation"],r["operands"],r["language"]),"message provenance")
        prompt,*_ = make_frames(r["messages"],encode,prompt=True)
        require(len(prompt)+cfg["max_new_tokens"]<=cfg["model"]["context_length"],"prompt budget")
        prompts[r["id"]]=prompt
        ids[r["id"]]=r
        groups[r["group_id"]].append(r["language"])
    eq(len(groups),4,"val bilingual groups")
    require(all(sorted(v)==["ar","en"] for v in groups.values()),"val bilingual coverage")
    return ids,prompts


def validate_rows(rows, cfg, records, prompts):
    table = vocab_bytes()
    inventory = [(m,r,s) for m in cfg["modes"] for r in records.values() for s in m["sample_indices"]]
    eq([(r["mode"],r["id"],r["sample_index"]) for r in rows],
       [(m["name"],r["id"],s) for m,r,s in inventory], "ordered unique rollout coverage")
    reasons,stops=Counter(),Counter()
    seeds=set()
    calls=work=0
    for row,(mode,rec,i) in zip(rows,inventory):
        eq(set(row),ROW30,"row schema")
        eq([row["model"],row["split"]],["grpo","val"],"val-only model")
        for name in ("id","group_id","language","operation","operands","expected"):
            eq(row[name],rec[name],"record provenance "+name)
        for name in ("temperature","top_k","top_p"):
            eq(row[name],mode[name],name)
        eq(row["method"],"greedy" if i==0 else "sample","method")
        seed=int(sha(f'{cfg["seed"]}|{rec["id"]}|{i}'.encode("utf-8"))[:16],16)%(1<<63)
        eq(row["seed"],seed,"stable paired seed")
        seeds.add(seed)
        n=raw_reward(row,rec,prompts[rec["id"]],table,cfg["max_new_tokens"],
                     cfg["model"]["context_length"],display=True)
        p=len(prompts[rec["id"]])
        eq(row["forward_calls"],n,"full-prefix calls")
        eq(row["forward_token_positions"],n*p+n*(n-1)//2,"full-prefix positions")
        calls+=n
        work+=n*p+n*(n-1)//2
        reasons[row["reason"]]+=1
        stops[row["stop_reason"]]+=1
    eq(len(seeds),40,"distinct original paired seeds")
    return {"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,
            "forward_calls":calls,"forward_token_positions":work},dict(reasons),dict(stops)


def prior_parity(rows, prior):
    old=[r for r in prior if (r["model"],r["split"])==("grpo","val")]
    new=[r for r in rows if r["mode"] in ("greedy","full")]
    old_by={(r["id"],r["sample_index"]):r for r in old}
    new_by={(r["id"],r["sample_index"]):r for r in new}
    eq([len(old),len(new),len(old_by),len(new_by)],[40]*4,"historical coverage")
    eq(set(old_by),set(new_by),"historical keys")
    for key,r in new_by.items():
        eq(set(old_by[key]),ROW_FIELDS,"historical row fields")
        eq({f:r[f] for f in ROW_FIELDS},old_by[key],"historical full row")
    return {"checked_rows":40,"matched_rows":40,"all_exact":True}


def summaries(rows,cfg):
    result=[]
    for m in cfg["modes"]:
        subset=[r for r in rows if r["mode"]==m["name"]]
        n=len(subset)
        eq(n,8*len(m["sample_indices"]),"mode width")
        attempts=defaultdict(list)
        reasons,stops=Counter(),Counter()
        tokens=work=0
        outputs=set()
        for r in subset:
            attempts[r["id"]].append(r["reward"])
            reasons[r["reason"]]+=1
            stops[r["stop_reason"]]+=1
            l=len(r["generated_ids"])
            tokens+=l
            work+=l*len(r["prompt_ids"])+l*(l-1)//2
            outputs.add(tuple(r["generated_ids"]))
        eq(len(attempts),8,"unique mode prompts")
        correct=sum(sum(x) for x in attempts.values())
        result.append({"mode":m["name"],"temperature":m["temperature"],"top_k":m["top_k"],"top_p":m["top_p"],
            "prompts":8,"attempts":n,"correct":correct,"reward_mean":correct/n,
            "prompts_with_success":sum(any(v) for v in attempts.values()),
            **{"reason_"+k:reasons[k] for k in REASONS},**{"stop_"+k:stops[k] for k in STOPS},
            "utf8_valid":sum(r["utf8_valid"] for r in subset),"generated_tokens":tokens,
            "tokens_per_completion":tokens/n,"forward_calls":tokens,
            "forward_token_positions":work,"forward_token_positions_per_completion":work/n,
            "distinct_completions":len(outputs)})
    return result


def audit(artifacts):
    cfg=load(CONFIG)
    report=load(artifacts/"ch30_report.json")
    prior,prior_report=check_protocol(cfg)
    eq(report["chapter"],30,"report chapter")
    eq(report["status"],"PASS","report status")
    eq(report["config"],cfg,"report config")
    eq(report["config_sha256"],CONFIG_SHA,"report config digest")
    eq(report["handoff"],cfg["handoff"],"handoff")
    eq(report["environment"],{"torch":"2.5.1+cpu","device":"cpu","dtype":"float32",
                              "threads":1,"deterministic_algorithms":True},"reported runtime")
    eq(set(report["artifacts"]),{"ch30_rollouts.jsonl","ch30_summary.csv"},"artifact inventory")
    for name,want in report["artifacts"].items():
        verify_meta(artifacts/name,want)
    weight=audit_weights(cfg,prior,prior_report,report)
    records,prompts=val_prompts(cfg,prior_report)
    eq(report["data"],{"split":"val","prompt_count":8,"prompt_plan_sha256":sha(canonical(prompts)),
                       "max_prompt_tokens":max(map(len,prompts.values())),
                       "train_tokens_encoded":0,"test_tokens_encoded":0},"data plan")
    fixtures=audit_fixtures(report["reward_fixtures"])
    rows=read_jsonl(artifacts/"ch30_rollouts.jsonl")
    budget,reasons,stops=validate_rows(rows,cfg,records,prompts)
    eq(report["budget"],budget,"reported budget")
    parity=prior_parity(rows,read_jsonl(ROOT/cfg["references"]["ch29_rollouts"]["path"]))
    eq(report["historical_parity"],parity,"reported parity")
    modes=summaries(rows,cfg)
    eq(report["summaries"],modes,"independent mode summaries")
    eq(csv_rows(artifacts/"ch30_summary.csv"),modes,"independent CSV summaries")
    return {"chapter":30,"status":"PASS","config_sha256":CONFIG_SHA,
            "report":meta(artifacts/"ch30_report.json"),"audited_artifacts":report["artifacts"],
            "source_reference_counts":{"ch30":len(cfg["references"]),"ch29":len(prior["references"])},
            "raw_checkpoint":weight,"validation_prompts_rebuilt":8,
            "test_tokenizations_by_audit":0,"model_forwards_by_audit":0,
            "budget":budget,"reasons":reasons,"stops":stops,"historical_parity":parity,
            "reward_fixtures":fixtures,"summaries":modes,
            "scope_limitations":[
                "Independent stdlib audit checks file bytes, payload shapes/digests, val prompts, IDs, seeds, EOS/UTF8, rewards, exact historical rows and derived counters.",
                "No new train or test encoding, no model execution, no mode ranking. Read-only execution flags are cross-checked recorded claims.",
                "Cannot certify that new sampling support matches logits without separate numerical oracle; counts are not latency, FLOPs or knowledge gains."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.artifacts)
    out=args.output or args.artifacts/"ch30_independent_audit.json"
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS independent CH30 audit:",result["budget"]["rollouts"],"val rollouts;",
          result["historical_parity"]["matched_rows"],"historical full rows;",
          result["budget"]["forward_calls"],"forwards;",result["budget"]["forward_token_positions"],"positions;",
          "zero model forwards by audit/test encodings")
    print("SHA-256",sha(out.read_bytes()))


if __name__=="__main__":
    main()
