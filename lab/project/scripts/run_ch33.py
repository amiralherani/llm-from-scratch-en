"""CH33 — frozen val experiment: speculative decoding with CH28 target and CH32 draft."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import torch

import run_ch30 as ch30
import run_ch32 as ch32
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from arabic_llm.quantized_checkpoint import load_quantized_checkpoint
from arabic_llm.speculative_engine import SpeculativeInferenceEngine
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/inference/ch33.json"
CONFIG_SHA256 = "2a9c262feb68cc1c997e82d7c337a535193fb2f0c12d360c8a2e0468eb9cb590"
FILES = ("ch33_report.json", "ch33_rollouts.jsonl", "ch33_summary.csv")
WORK_FIELDS = (
    "target_forward_calls", "target_forward_token_positions",
    "draft_forward_calls", "draft_forward_token_positions",
    "rounds", "proposed_tokens", "accepted_tokens", "discarded_tokens", "rejections",
    "correction_tokens", "bonus_tokens", "target_rollback_positions", "draft_rollback_positions",
    "peak_target_cache_bytes", "peak_draft_cache_bytes", "peak_combined_cache_bytes",
)
BASELINE_FIELDS = (
    "historical_target_calls", "historical_target_positions",
    "sequential_same_length_calls", "sequential_same_length_positions",
    "same_generated_ids", "same_stop_reason", "same_reward",
)
ROW_FIELDS = ch30.ROW_FIELDS | set(WORK_FIELDS) | set(BASELINE_FIELDS) | {"gamma", "events"}
KEY = lambda row: (row["mode"], row["id"], row["sample_index"])
DRAFT = {"variant":"int4","bits":4,"group_size":32,
         "model_sha256":"3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7",
         "selection_rule":"Predeclared CH32 INT4 reconstruction for pedagogical demonstration, not chosen by evaluation."}


def path(cfg, key):
    return ROOT / cfg["references"][key]["path"]


def load_config():
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH33 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for k,v in cfg["references"].items():
        p=path(cfg,k)
        require(p.resolve().is_relative_to(ROOT.resolve()) and file_meta(p)["sha256"]==v["sha256"],
                f"CH33 frozen reference {k}")
    cfg32,prior,original,prior_report = ch32.load_config()
    report32 = json.loads(path(cfg,"ch32_report").read_bytes())
    require(cfg["references"]["ch31_config"]["sha256"]==ch32.ch31.CONFIG_SHA256
            and cfg["references"]["ch32_config"]["sha256"]==ch32.CONFIG_SHA256
            and report32["config"]==cfg32 and report32["config_sha256"]==ch32.CONFIG_SHA256
            and report32["chapter"]==32 and report32["status"]=="PASS"
            and report32["original_model_sha256_after"]==cfg["model_sha256"],
            "CH33 inherited CH32 identity")
    for k in ("device","dtype","threads","split","prompt_count","max_new_tokens","seed","model","model_sha256","modes","handoff"):
        require(cfg[k]==prior[k], f"CH33 inherited {k}")
    require(cfg["draft"]==DRAFT and cfg["gamma"]==4 and
            cfg["budget"]==dict(rollouts=168,greedy_exact_required=8,sampled_rollouts=160,
                                model_updates=0,test_model_evaluations=0),"CH33 predeclared draft/gamma/budget")
    variant=report32["variants"]["int4"]
    require(variant["checkpoint"]==file_meta(path(cfg,"draft_checkpoint"))
            and variant["metadata"]["reconstructed_model_sha256"]==DRAFT["model_sha256"]
            and variant["metadata"]["source_model_sha256"]==cfg["model_sha256"]
            and variant["metadata"]["source_checkpoint_sha256"]==cfg["references"]["grpo_checkpoint"]["sha256"],
            "CH33 draft lineage")
    require(prior_report["artifacts"]=={"ch31_rollouts.jsonl":file_meta(path(cfg,"ch31_rollouts")),
                                       "ch31_summary.csv":file_meta(path(cfg,"ch31_summary"))},
            "CH33 CH31 artifact binding")
    return cfg,prior,original,prior_report,report32


def prepare(cfg, original, prior_report, report32):
    """Restoring the original target and the draft chosen in advance (INT4 restored to FP32)."""
    target,tokenizer,meta,records,prompts=ch30.prepare(original)
    draft,loaded=load_quantized_checkpoint(path(cfg,"draft_checkpoint"),model_config=target.config,
           bits=cfg["draft"]["bits"],group_size=cfg["draft"]["group_size"],
           source_checkpoint_sha256=cfg["references"]["grpo_checkpoint"]["sha256"],
           source_model_sha256=cfg["model_sha256"],tokenizer_path=path(cfg,"tokenizer"))
    require(loaded==report32["variants"]["int4"]["metadata"],"CH33 loaded draft metadata")
    ch30.ch27.guard_model(target,cfg["model_sha256"])
    ch30.ch27.guard_model(draft,DRAFT["model_sha256"])
    require(target is not draft and target.config==draft.config and
            all(a.data_ptr()!=b.data_ptr() for a,b in zip(target.parameters(),draft.parameters())),
            "CH33 independent parameters")
    for model in (target,draft):
        require(model.lm_head_weight is model.token_embedding.weight
                and sum(p.numel() for p in model.parameters())==cfg["model"]["parameters"]
                and all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
                "CH33 FP32 tied model contract")
    require(digest(prompts)==prior_report["data"]["prompt_plan_sha256"] and
            len(prompts)==cfg["prompt_count"],"CH33 val prompt plan")
    return target,draft,tokenizer,records,prompts,meta,loaded


def row_from_result(cfg,mode,rec,i,seed,result,tokenizer,historical,prompts):
    require(result.prompt_ids==prompts[rec.id] and result.ids==result.prompt_ids+result.generated_ids,
            "CH33 prompt/completion framing")
    reward=ch30.score_completion(tokenizer,result.generated_ids,rec.spec,stop_reason=result.stop_reason)
    require(reward.expected==rec.expected and reward.reward in (0,1) and
            reward.reason in ch30.ch27.REASONS and result.stop_reason in ch30.STOP_REASONS,
            "CH33 reward contract")
    n=len(result.generated_ids)
    p=len(result.prompt_ids)
    actual={k:getattr(result,k) for k in WORK_FIELDS}
    require(result.forward_calls==actual["target_forward_calls"]+actual["draft_forward_calls"] and
            result.forward_token_positions==actual["target_forward_token_positions"]+actual["draft_forward_token_positions"],
            "CH33 actual total counters")
    require(actual["proposed_tokens"]==actual["accepted_tokens"]+actual["discarded_tokens"]
            and n==actual["accepted_tokens"]+actual["correction_tokens"]+actual["bonus_tokens"]
            and actual["rejections"]==actual["correction_tokens"]
            and actual["target_rollback_positions"]==actual["draft_rollback_positions"]==actual["discarded_tokens"],
            "CH33 speculative accounting")
    row={"model":"grpo","split":"val","id":rec.id,"group_id":rec.group_id,
         "language":rec.language,"operation":rec.spec.operation,"operands":list(rec.spec.operands),
         "expected":rec.expected,"method":"greedy" if i==0 else "sample","sample_index":i,"seed":seed,
         "temperature":mode["temperature"],"top_k":mode["top_k"],"top_p":mode["top_p"],"mode":mode["name"],
         "prompt_ids":list(result.prompt_ids),"generated_ids":list(result.generated_ids),
         "stop_reason":result.stop_reason,"text":result.text,"utf8_valid":result.utf8_valid,
         "reward":reward.reward,"reason":reward.reason,"parsed":reward.parsed,
         "forward_calls":result.forward_calls,"forward_token_positions":result.forward_token_positions,
         **actual,"gamma":cfg["gamma"],
         # a JSON roundtrip turns a tuple into a list without changing the measured values.
         "events":json.loads(json.dumps([asdict(e) for e in result.events],allow_nan=False)),
         "historical_target_calls":historical["forward_calls"],
         "historical_target_positions":historical["forward_token_positions"],
         "sequential_same_length_calls":n,"sequential_same_length_positions":p+n-1 if n else 0,
         "same_generated_ids":list(result.generated_ids)==historical["generated_ids"],
         "same_stop_reason":result.stop_reason==historical["stop_reason"],
         "same_reward":reward.reward==historical["reward"]}
    require(set(row)==ROW_FIELDS,"CH33 row schema")
    if mode["name"]=="greedy":
        require(row["same_generated_ids"] and row["same_stop_reason"] and row["same_reward"],
                "CH33 greedy historical parity")
    return row


def aggregate(rows):
    require(rows,"CH33 nonempty aggregation")
    sums=tuple(k for k in WORK_FIELDS if not k.startswith("peak_"))+BASELINE_FIELDS+(
        "forward_calls","forward_token_positions")
    totals={k:sum(r[k] for r in rows) for k in sums}
    for k in WORK_FIELDS:
        if k.startswith("peak_"):
            totals[k]=max(r[k] for r in rows)
    totals.update(acceptance_rate=totals["accepted_tokens"]/max(1,totals["proposed_tokens"]),
                  target_calls_saved_vs_same_length=totals["sequential_same_length_calls"]-totals["target_forward_calls"],
                  target_positions_delta_vs_same_length=totals["target_forward_token_positions"]-totals["sequential_same_length_positions"],
                  total_positions_delta_vs_same_length=totals["forward_token_positions"]-totals["sequential_same_length_positions"])
    return totals


def summary_rows(rows,cfg):
    result=[]
    for base in ch30.summary_rows(rows,cfg):
        sub=[r for r in rows if r["mode"]==base["mode"]]
        result.append({**base,**aggregate(sub)})
    return result


def execute(output):
    output=Path(output)
    require(not any((output/f).exists() for f in FILES),"CH33 outputs already exist; use fresh directory")
    cfg,prior,original,prior_report,report32=load_config()
    target,draft,tokenizer,records,prompts,meta,loaded=prepare(cfg,original,prior_report,report32)
    rng_before,py_before=torch.get_rng_state().clone(),random.getstate()
    before={k:file_meta(path(cfg,k)) for k in ("grpo_checkpoint","draft_checkpoint")}
    old=[json.loads(s) for s in path(cfg,"ch31_rollouts").read_text(encoding="utf-8").splitlines()]
    index=ch30.index_unique(old,KEY)
    require(len(old)==len(index)==cfg["budget"]["rollouts"] and all(r["split"]=="val" for r in old),
            "CH33 historical val inventory")
    engine=SpeculativeInferenceEngine(target,draft,tokenizer,tokenizer_path=path(cfg,"tokenizer"))
    rows=[]
    for mode in cfg["modes"]:
        sampling=ch30.SamplingConfig(temperature=mode["temperature"],top_k=mode["top_k"],top_p=mode["top_p"])
        for rec in records:
            for i in mode["sample_indices"]:
                seed=ch30.ch27.rollout_seed(cfg,rec.id,i)
                historical=index[(mode["name"],rec.id,i)]
                result=engine.generate_chat(rec.messages,sampling=sampling,max_new_tokens=cfg["max_new_tokens"],
                                            seed=seed,gamma=cfg["gamma"])
                row=row_from_result(cfg,mode,rec,i,seed,result,tokenizer,historical,prompts)
                for k in ("prompt_ids","seed","method","temperature","top_k","top_p","id","group_id","split","expected"):
                    require(row[k]==historical[k],"CH33 paired input/mode/seed")
                rows.append(row)
    require(list(map(KEY,rows))==list(map(KEY,old)),"CH33 exact ordered coverage")
    ch30.ch27.guard_model(target,cfg["model_sha256"])
    ch30.ch27.guard_model(draft,DRAFT["model_sha256"])
    require(before=={k:file_meta(path(cfg,k)) for k in before},"CH33 target/draft checkpoint unchanged")
    require(torch.equal(rng_before,torch.get_rng_state()) and py_before==random.getstate(),
            "CH33 global RNG changed")
    summaries=summary_rows(rows,cfg)
    totals=aggregate(rows)
    greedy=[r for r in rows if r["mode"]=="greedy"]
    sampled=[r for r in rows if r["mode"]!="greedy"]
    require(len(greedy)==8 and all(r["same_generated_ids"] for r in greedy) and len(sampled)==160,
            "CH33 greedy/sample coverage")
    output.mkdir(parents=True,exist_ok=True)
    ch30.ch27.write_rollouts(output/FILES[1],rows)
    write_csv(output/FILES[2],summaries)
    report={"chapter":33,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
            "environment":prior_report["environment"],"source_model":prior_report["model"],
            "target":{"checkpoint":before["grpo_checkpoint"],"model_sha256_after":model_digest(target),
                      "runtime_fp32_parameter_bytes":sum(p.numel()*p.element_size() for p in target.parameters())},
            "draft":{"checkpoint":before["draft_checkpoint"],"metadata":loaded,"model_sha256_after":model_digest(draft),
                     "runtime_fp32_parameter_bytes":sum(p.numel()*p.element_size() for p in draft.parameters())},
            "data":prior_report["data"],"handoff":cfg["handoff"],
            "guards":{"target_checkpoint_unchanged":True,"draft_checkpoint_unchanged":True,"torch_rng_unchanged":True,
                      "python_rng_unchanged":True,"target_and_draft_frozen_eval_gradients_absent":True},
            "historical_comparison":{"greedy_checked":len(greedy),"greedy_exact":sum(r["same_generated_ids"] for r in greedy),
                                     "sampled_checked":len(sampled),"sampled_same_ids":sum(r["same_generated_ids"] for r in sampled),
                                     "same_reward":totals["same_reward"],"same_stop_reason":totals["same_stop_reason"],
                                     "correct":sum(r["reward"] for r in rows),
                                     "baseline_correct":sum(r["reward"] for r in old)},
            "budget":{"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,**totals},
            "summaries":summaries,"artifacts":{f:file_meta(output/f) for f in FILES[1:]},
            "limitations":["Draft is INT4 only while stored; both runtime models and KV caches are FP32 with equal architecture sizes.",
                           "Same realized length sequential work is arithmetic, not a replay of different stochastic draws or a speed benchmark.",
                           "Historical work uses actual CH31 outputs; speculative stochastic paths need not share token IDs even with the same seed.",
                           "Work counts include proposals later discarded; cache bytes count live stored KV tensor payloads, not peak allocator/RSS.",
                           "Frozen eight val prompts, no model updates, no test evaluation or new reasoning or quality claim."]}
    write_json(output/FILES[0],report)
    for r in summaries:
        print(f'{r["mode"]}: target={r["target_forward_calls"]}, draft={r["draft_forward_calls"]}, '
              f'accepted={r["accepted_tokens"]}/{r["proposed_tokens"]}, '
              f'same IDs={r["same_generated_ids"]}/{r["attempts"]}',flush=True)
    print(f'PASS CH33 {len(rows)} val rollouts; greedy exact 8/8; target calls={totals["target_forward_calls"]}; '
          f'draft calls={totals["draft_forward_calls"]}; accepted={totals["accepted_tokens"]}/{totals["proposed_tokens"]}',flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    execute(parser.parse_args().output_dir)

if __name__=="__main__":
    main()
