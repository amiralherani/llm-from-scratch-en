"""CH30: a closed, inference-only experiment on the inherited val, with the new chapter's engine."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
import run_ch27 as ch27
import run_ch29 as ch29
from arabic_llm.inference_engine import InferenceEngine
from arabic_llm.rlvr_data import load_rlvr_splits
from arabic_llm.rlvr_reward import score_completion, run_reward_fixtures
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/inference/ch30.json"
CONFIG_SHA256 = "abd492b557c47effa085d8760445b706a427783987d7f892a41aca204becd9ce"
FILES = ("ch30_report.json", "ch30_rollouts.jsonl", "ch30_summary.csv")
ROW_FIELDS = ch29.ROW_FIELDS | {"mode", "top_p", "forward_calls", "forward_token_positions"}
STOP_REASONS = ("eos", "context_limit", "max_new_tokens")


def path(cfg,key):
    return ROOT / cfg["references"][key]["path"]


def load_config():
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH30 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for key, ref in cfg["references"].items():
        require(file_meta(ROOT / ref["path"])["sha256"] == ref["sha256"], f"CH30 dependency: {key}")
    require(cfg["split"] == "val" and cfg["prompt_count"] == 8
            and cfg["budget"]["model_updates"] == cfg["budget"]["test_model_evaluations"] == 0
            and cfg["budget"]["rollouts"] == cfg["prompt_count"] * sum(len(m["sample_indices"]) for m in cfg["modes"]),
            "CH30 frozen budget mismatch")
    return cfg


def read_json(cfg,key):
    return json.loads(path(cfg,key).read_bytes())


def read_rollouts(cfg):
    return [json.loads(line) for line in path(cfg,"ch29_rollouts").read_text(encoding="utf-8").splitlines()]


def prepare(cfg):
    """Restore the five as in the previous chapter, then take the GRPO end of the chain in order, not by reward."""
    prior_cfg = ch29.load_config()
    prior_report = read_json(cfg,"ch29_report")
    require(prior_report["chapter"] == 29 and prior_report["status"] == "PASS"
            and prior_report["config"] == prior_cfg
            and prior_report["config_sha256"] == cfg["references"]["ch29_config"]["sha256"]
            and prior_report["artifacts"]["ch29_rollouts.jsonl"] == file_meta(path(cfg,"ch29_rollouts"))
            and cfg["handoff"] == prior_cfg["handoff"] == prior_report["handoff"]
            and cfg["handoff"]["model"] == "grpo" and not cfg["handoff"]["new_checkpoint"]
            and cfg["model"] == prior_cfg["model"] and cfg["seed"] == prior_cfg["seed"]
            and cfg["max_new_tokens"] == prior_cfg["generation"]["max_new_tokens"],
            "CH30 upstream binding mismatch")
    models,meta,tokenizer = ch29.prepare_models(prior_cfg)
    model = models[cfg["handoff"]["model"]]
    expected = cfg["model_sha256"]
    require(expected == meta["grpo"]["model_sha256_before"]
            == prior_report["models"]["grpo"]["model_sha256_after"]
            and cfg["references"]["grpo_checkpoint"]["sha256"]
            == prior_report["models"]["grpo"]["checkpoint_sha256"]
            == meta["grpo"]["checkpoint_sha256"], "CH30 selected model lineage mismatch")
    ch27.guard_model(model,expected)
    require(torch.get_num_threads() == cfg["threads"] and torch.are_deterministic_algorithms_enabled(),
            "CH30 CPU determinism")
    # check the identities of all the splits; only val records go to tokenizing or to the model.
    data = load_rlvr_splits(ROOT)
    require(data.fingerprint == prior_report["frozen_data"]["fingerprint"]
            and dict(data.split_fingerprints) == prior_report["frozen_data"]["split_fingerprints"],
            "CH30 data identity mismatch")
    records = tuple(data.splits["val"])
    require(len(records) == cfg["prompt_count"], "CH30 validation split size")
    prompts = ch29.encode_records(prior_cfg,tokenizer,records)
    require(all(len(ids)+cfg["max_new_tokens"] <= cfg["model"]["context_length"] for ids in prompts.values()),
            "CH30 prompt generation budget")
    return model,tokenizer,meta["grpo"],records,prompts


def probe_mode(cfg,mode,engine,tokenizer,records,prompts):
    """Real generation with fixed local seeds; no choosing of filters after looking at the results."""
    sampling = SamplingConfig(temperature=mode["temperature"],top_k=mode["top_k"],top_p=mode["top_p"])
    rows = []
    for record in records:
        for i in mode["sample_indices"]:
            seed = ch27.rollout_seed(cfg,record.id,i)
            result = engine.generate_chat(record.messages,sampling=sampling,max_new_tokens=cfg["max_new_tokens"],seed=seed)
            require(result.prompt_ids == prompts[record.id]
                    and result.ids == result.prompt_ids + result.generated_ids,
                    "CH30 prompt/completion framing")
            n,p = len(result.generated_ids),len(result.prompt_ids)
            require(result.forward_calls == n and result.forward_token_positions == n*p+n*(n-1)//2,
                    "CH30 full-prefix work count")
            reward = score_completion(tokenizer,result.generated_ids,record.spec,stop_reason=result.stop_reason)
            require(reward.expected == record.expected and reward.reward in (0,1)
                    and reward.reason in ch27.REASONS and result.stop_reason in STOP_REASONS,
                    "CH30 reward contract")
            rows.append({"model":"grpo","split":"val","id":record.id,"group_id":record.group_id,
                "language":record.language,"operation":record.spec.operation,"operands":list(record.spec.operands),
                "expected":record.expected,"method":"greedy" if i==0 else "sample","sample_index":i,"seed":seed,
                "temperature":mode["temperature"],"top_k":mode["top_k"],"top_p":mode["top_p"],"mode":mode["name"],
                "prompt_ids":list(result.prompt_ids),"generated_ids":list(result.generated_ids),
                "stop_reason":result.stop_reason,"text":result.text,"utf8_valid":result.utf8_valid,
                "reward":reward.reward,"reason":reward.reason,"parsed":reward.parsed,
                "forward_calls":result.forward_calls,"forward_token_positions":result.forward_token_positions})
    return rows


def index_unique(rows,key):
    out = {}
    for row in rows:
        identity = key(row)
        require(identity not in out,"duplicate rollout")
        out[identity] = row
    return out


def historical_parity(rows,prior,expected=40):
    """The two old cases only: every CH29 field equal, not just the accuracy."""
    old = [r for r in prior if r["model"] == "grpo" and r["split"] == "val"]
    current = [r for r in rows if r["mode"] in ("greedy","full")]
    key = lambda r:(r["id"],r["sample_index"])
    a,b = index_unique(old,key),index_unique(current,key)
    require(len(a) == len(b) == expected and a.keys() == b.keys(),"CH30 historical coverage")
    for k, r in b.items():
        require(set(r)==ROW_FIELDS and set(a[k])==ch29.ROW_FIELDS,"CH30 historical row schema")
        require(all(r[f]==a[k][f] for f in ch29.ROW_FIELDS),f"CH30 historical output drift: {k}")
    return {"checked_rows":expected,"matched_rows":expected,"all_exact":True}


def validate_coverage(rows,cfg,prompts):
    keys = index_unique(rows,lambda r:(r["mode"],r["id"],r["sample_index"]))
    expected = {(mode["name"],pid,i) for mode in cfg["modes"] for pid in prompts for i in mode["sample_indices"]}
    require(set(keys)==expected and len(rows)==cfg["budget"]["rollouts"],"CH30 rollout coverage")
    require(all(set(r)==ROW_FIELDS and r["split"]=="val" and r["model"]=="grpo"
                and r["prompt_ids"]==list(prompts[r["id"]]) for r in rows), "CH30 row/split contract")


def summary_rows(rows,cfg):
    result=[]
    for mode in cfg["modes"]:
        sub=[r for r in rows if r["mode"]==mode["name"]]
        reasons=Counter(r["reason"] for r in sub)
        stops=Counter(r["stop_reason"] for r in sub)
        prompt_scores={}
        for r in sub:
            prompt_scores.setdefault(r["id"],[]).append(r["reward"])
        n=len(sub)
        require(n==cfg["prompt_count"]*len(mode["sample_indices"])
                and len(prompt_scores)==cfg["prompt_count"],"CH30 summary coverage")
        correct=sum(r["reward"] for r in sub)
        tokens=sum(len(r["generated_ids"]) for r in sub)
        work=sum(r["forward_token_positions"] for r in sub)
        result.append({"mode":mode["name"],"temperature":mode["temperature"],"top_k":mode["top_k"],"top_p":mode["top_p"],
                "prompts":len(prompt_scores),"attempts":n,"correct":correct,"reward_mean":correct/n,
                "prompts_with_success":sum(any(scores) for scores in prompt_scores.values()),
                **{"reason_"+r:reasons[r] for r in ch27.REASONS},
                **{"stop_"+r:stops[r] for r in STOP_REASONS},
                "utf8_valid":sum(r["utf8_valid"] for r in sub),"generated_tokens":tokens,"tokens_per_completion":tokens/n,
                "forward_calls":sum(r["forward_calls"] for r in sub),
                "forward_token_positions":work,"forward_token_positions_per_completion":work/n,
                "distinct_completions":len({tuple(r["generated_ids"]) for r in sub})})
    return result


def execute(output):
    output=Path(output)
    require(not any((output/f).exists() for f in FILES),"CH30 outputs already exist; use fresh directory")
    cfg=load_config()
    model,tokenizer,meta,records,prompts=prepare(cfg)
    expect=cfg["model_sha256"]
    ch27.guard_model(model,expect)
    rng_before,py_before=torch.get_rng_state().clone(),random.getstate()
    checkpoint_before=file_meta(path(cfg,"grpo_checkpoint"))
    engine=InferenceEngine(model,tokenizer,tokenizer_path=path(cfg,"tokenizer"))
    fixtures=run_reward_fixtures()
    require(len(fixtures)>=24 and all(f["passed"] for f in fixtures),"CH30 reward fixtures")
    rows=[]
    for mode in cfg["modes"]:
        rows.extend(probe_mode(cfg,mode,engine,tokenizer,records,prompts))
    validate_coverage(rows,cfg,prompts)
    parity=historical_parity(rows,read_rollouts(cfg),cfg["budget"]["historical_parity"])
    require(torch.equal(rng_before,torch.get_rng_state()) and py_before==random.getstate(),"CH30 global RNG changed")
    ch27.guard_model(model,expect)
    require(checkpoint_before==file_meta(path(cfg,"grpo_checkpoint")),"CH30 checkpoint changed")
    summaries=summary_rows(rows,cfg)
    report={"chapter":30,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
        "environment":{"torch":str(torch.__version__),"device":"cpu","dtype":"float32",
                       "threads":torch.get_num_threads(),"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
        "model":{**meta,"model_sha256_after":model_digest(model),"python_rng_unchanged":True,
                 "torch_rng_unchanged":True,"checkpoint_file_unchanged":True,"gradients_absent":True},
        "data":{"split":"val","prompt_count":len(prompts),"prompt_plan_sha256":digest(prompts),
                "max_prompt_tokens":max(map(len,prompts.values())),"train_tokens_encoded":0,"test_tokens_encoded":0},
        "budget":{"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,
                "forward_calls":sum(r["forward_calls"] for r in rows),
                "forward_token_positions":sum(r["forward_token_positions"] for r in rows)},
        "historical_parity":parity,"reward_fixtures":fixtures,"summaries":summaries,
        "handoff":cfg["handoff"],"limitations":[
            "Fixed val-only inspection on the inherited 8 prompts (4 bilingual task groups); no tuning or new test scoring.",
            "Neither different decoding modes nor more samples prove new knowledge or reasoning.",
            "No mode selected from metrics. No checkpoint created, changed or trained.",
            "Forward-token positions count full-prefix model input positions, not runtime, FLOPs or memory usage.",
            "No KV cache, batching or performance comparison in CH30."]}
    output.mkdir(parents=True,exist_ok=True)
    ch27.write_rollouts(output/FILES[1],rows)
    write_csv(output/FILES[2],summaries)
    report["artifacts"]={f:file_meta(output/f) for f in FILES[1:]}
    write_json(output/FILES[0],report)
    for r in summaries:
        print(f'{r["mode"]:23s}: {r["correct"]}/{r["attempts"]} correct; '
              f'{r["stop_eos"]} EOS; {r["forward_calls"]} forwards; {r["forward_token_positions"]} positions',flush=True)
    print(f"PASS CH30: {len(rows)} actual val rollouts; {parity['matched_rows']}/40 exact historical rows; zero test scoring/updates",flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=p.parse_args()
    execute(args.output_dir)


if __name__=="__main__":
    main()
