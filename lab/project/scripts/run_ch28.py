"""CH28: an independent SFT bootstrap, then GRPO with real rewards from CH27."""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import torch
from run_ch23 import ROOT,digest,file_meta,require,write_json
from run_ch26 import prepare as prepare_dpo,reference_guard
import run_ch27 as ch27
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_batch import collate_chat_encodings
from arabic_llm.chat_template import Message,encode_chat
from arabic_llm.grpo import GRPOTrainer
from arabic_llm.grpo_checkpoint import GRPOBinding,load_grpo_checkpoint,save_grpo_checkpoint
from arabic_llm.grpo_rollout import collect_rollout_groups,collate_rollout_groups,groups_from_ch27,cache_rollout_logprobs
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.sft import SFTTrainer,evaluate_sft
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.rlvr_reward import score_completion,run_reward_fixtures
from arabic_llm.chat_generation import generate_chat

CONFIG = ROOT/"configs/training/ch28.json"
CONFIG_SHA256 = "782ffda7b2b3ea304c15e5e71c1df9a147ced4899b4a99aaae552a03b8c505d3"
REPORT,BOOTSTRAP,TERMINAL = "ch28_report.json","ch28_bootstrap.ckpt","ch28_grpo.ckpt"
BOOT_HISTORY,CONTROL_HISTORY,TRAIN_ROLLOUTS,GRPO_HISTORY,EVAL_ROLLOUTS = (
    "ch28_bootstrap_history.jsonl","ch28_control_history.jsonl","ch28_train_rollouts.jsonl",
    "ch28_grpo_history.jsonl","ch28_eval_rollouts.jsonl")
FILES=(REPORT,BOOTSTRAP,TERMINAL,BOOT_HISTORY,CONTROL_HISTORY,TRAIN_ROLLOUTS,GRPO_HISTORY,EVAL_ROLLOUTS)

def chunks(rows,n):
    return tuple(tuple(rows[i:i+n]) for i in range(0,len(rows),n))

def path(cfg,key): return ROOT/cfg["references"][key]["path"]

def load_config():
    raw=CONFIG.read_bytes()
    require(sha256(raw).hexdigest()==CONFIG_SHA256,"CH28 config changed")
    cfg=json.loads(raw)
    for k,r in cfg["references"].items():
        require(file_meta(ROOT/r["path"])["sha256"]==r["sha256"],f"dependency {k}")
    return cfg

def prepare():
    cfg,c27=load_config(),ch27.load_config()
    r27=json.loads(path(cfg,"ch27_report").read_bytes())
    require(r27["chapter"]==27 and r27["status"]=="PASS" and r27["config"]==c27 and
            r27["candidate_selection"]["selected"]=="sft" and not r27["candidate_selection"]["selected_signal_present"],
            "CH27 control identity")
    previous=prepare_dpo()
    model,ref,tokenizer=previous["policy"],previous["reference"],previous["tokenizer"]
    require(model_digest(model)==model_digest(ref)==cfg["initial_model_sha256"],"wrong initial SFT")
    reference_guard(ref,model)
    records,prompts,meta=ch27.prepare_data(c27,tokenizer,model.config.context_length)
    require(meta==r27["frozen_data"] and meta["fingerprint"]==cfg["dataset_fingerprint"],"data identity")
    require(all(f["passed"] for f in run_reward_fixtures()),"reward contract")
    raw=[json.loads(line) for line in path(cfg,"ch27_rollouts").read_text().splitlines()]
    # tokenizing train only: the prompt, the right answer, then EOS.
    enc=tuple(encode_chat(tokenizer,r.messages+(Message("assistant",str(r.expected)),),
                         max_tokens=model.config.context_length) for r in records["train"])
    for r,e in zip(records["train"],enc):
        require(e.ids[:len(prompts[r.id])]==prompts[r.id] and e.ids[-1]==tokenizer.EOS_ID,"wrong framing")
    b=cfg["bootstrap"]
    def collate(ix):
        return collate_chat_encodings([enc[i] for i in ix],vocab_size=model.config.vocab_size,
                    max_context=model.config.context_length,tokenizer=tokenizer)
    ids=tuple(range(len(enc)))
    plan=[]
    for ep in range(1,b["epochs"]+1):
        order=list(ids)
        random.Random(b["data_order_seed"]+ep).shuffle(order)
        plan.append(chunks(chunks(order,b["batch_size"]),b["accumulation_steps"]))
        require(Counter(i for w in plan[-1] for mb in w for i in mb)==Counter(ids),"coverage")
    require(sum(map(len,plan))==b["attempted_updates"],"wrong bootstrap budget")
    fixed=tuple(collate(ix) for ix in chunks(ids,b["batch_size"]))
    return cfg,c27,model,ref,tokenizer,records,prompts,meta,raw,plan,collate,fixed

def optimizer_schedule(model,cfg,c,total):
    h=cfg["optimizer"]
    opt=ReferenceAdamW(model.parameters(),lr=c["peak_lr"],betas=tuple(h["betas"]),
                       eps=h["eps"],weight_decay=h["weight_decay"])
    sch=WarmupCosineSchedule(total_steps=total,warmup_steps=c["warmup_steps"],
                             peak_lr=c["peak_lr"],min_lr=c["min_lr"])
    require(not opt.state,"optimizer not fresh")
    return opt,sch

def grpo_trainer(model,reference,cfg):
    g=cfg["grpo"]
    opt,sch=optimizer_schedule(model,cfg,g,g["potential_updates"])
    return GRPOTrainer(model,reference,opt,sch,clip_epsilon=g["clip_ratio"],beta=g["beta"],
                       adv_epsilon=g["adv_eps"],max_grad_norm=g["max_grad_norm"]),opt

def frozen_copy(model):
    ref=deepcopy(model)
    ref.requires_grad_(False).eval()
    reference_guard(ref,model)
    require(model_digest(ref)==model_digest(model),"bad clone")
    return ref

def group_stats(groups):
    counts=[sum(s.reward.reward for s in g.samples) for g in groups]
    sizes=[len(g.samples) for g in groups]
    return {"groups":len(groups),"samples":sum(sizes),"correct":sum(counts),
            "mixed_groups":sum(0<n<k for n,k in zip(counts,sizes)),"all_zero_groups":counts.count(0),
            "all_one_groups":sum(n==k for n,k in zip(counts,sizes)),
            "reason_counts":dict(sorted(Counter(s.reward.reason for g in groups for s in g.samples).items()))}

def control(initial,reference,cfg,tokenizer,records,raw):
    policy=deepcopy(initial)
    trainer,opt=grpo_trainer(policy,reference,cfg)
    g,z=cfg["grpo"],cfg["zero_signal_control"]
    groups=groups_from_ch27(raw,records["train"],tokenizer,model="sft",group_size=g["group_size"],
                           max_new_tokens=g["max_new_tokens"])
    stats=group_stats(groups)
    require(stats["groups"]==stats["all_zero_groups"]==z["expected_all_zero_groups"],"actual zero groups")
    before=model_digest(policy)
    old=frozen_copy(policy)
    opt_before=opt.state_dict()
    history=[]
    for block in chunks(groups,z["batch_size_groups"]):
        batch=collate_rollout_groups(block,records["train"],tokenizer,max_context=policy.config.context_length,
                                     group_size=g["group_size"],max_new_tokens=g["max_new_tokens"])
        row=trainer.step(cache_rollout_logprobs(batch,old,reference))
        require(not row["updated"] and row["skip_reason"]=="no_signal" and trainer.successful_steps==0
                and model_digest(policy)==before and opt.state_dict()==opt_before
                and not any(p.grad is not None for p in policy.parameters()),"zero-signal mutation")
        history.append({"record_ids":list(batch.record_ids),**row})
    require(trainer.attempted_steps==z["attempted_updates"] and
            model_digest(old)==model_digest(reference)==model_digest(initial)==before,"control drift")
    return {**stats,"attempted_updates":trainer.attempted_steps,"successful_updates":trainer.successful_steps,
            "model_sha256_before":before,"model_sha256_after":model_digest(policy),
            "optimizer_and_schedule_unchanged":True,"fresh_optimizer_state_count":len(opt.state),
            "evaluation_alias":"CH27 SFT (identical weight and evaluation settings)"},history

def checkpoint(output,name,model,cfg,stage,parent,success,attempted):
    r=cfg["references"]
    b=GRPOBinding(model_config=model.config,tokenizer_sha256=r["tokenizer"]["sha256"],
        template_sha256=r["template"]["sha256"],dataset_manifest_sha256=r["dataset_manifest"]["sha256"],
        dataset_fingerprint=cfg["dataset_fingerprint"],sft_checkpoint_sha256=r["sft_checkpoint"]["sha256"],
        config_sha256=CONFIG_SHA256,stage=stage,parent_model_sha256=parent,reference_model_sha256=parent,
        successful_updates=success,attempted_updates=attempted)
    file=output/name
    save_grpo_checkpoint(file,model,b)
    restored=load_grpo_checkpoint(file,b,tokenizer_path=path(cfg,"tokenizer"))
    sha=model_digest(model)
    require(model_digest(restored)==sha,"reload differs")
    return {"filename":name,**file_meta(file),"model_sha256":sha,"binding":b.to_dict(),
            "weights_only":True,"resumable_training":False,"exact_reload":True}

def bootstrap(model,cfg,records,plan,collate,fixed,output):
    b=cfg["bootstrap"]
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    opt,sch=optimizer_schedule(model,cfg,b,b["attempted_updates"])
    trainer=SFTTrainer(model,opt,sch,accumulation_steps=b["accumulation_steps"],max_grad_norm=b["max_grad_norm"])
    before=model_digest(model)
    start=asdict(evaluate_sft(model,fixed))
    history,observations=[],[]
    for ep,windows in enumerate(plan,1):
        for w,indices in enumerate(windows,1):
            result=trainer.train_window(tuple(collate(ix) for ix in indices))
            history.append({"epoch":ep,"window":w,"records":[[records["train"][i].id for i in ix] for ix in indices],
                            **asdict(result),"successful_updates_after":trainer.completed_updates})
        m=asdict(evaluate_sft(model,fixed))
        observations.append({"epoch":ep,"successful_updates":trainer.completed_updates,**m})
        if ep==1 or ep%8==0:
            print(f"bootstrap epoch={ep:02d} train NLL={m['mean_nll']:.6f} updates={trainer.completed_updates}",flush=True)
    require(trainer.attempted_windows==b["attempted_updates"] and trainer.completed_updates>0,"bootstrap budget/failure")
    meta=checkpoint(output,BOOTSTRAP,model,cfg,"bootstrap",before,trainer.completed_updates,trainer.attempted_windows)
    return {"initial_model_sha256":before,"initial_train_sft":start,"epochs":observations,
            "attempted_updates":trainer.attempted_windows,"successful_updates":trainer.completed_updates,
            "skipped_updates":trainer.attempted_windows-trainer.completed_updates,
            "targets_consumed":sum(r["target_count"] for r in history),
            "targets_updated":sum(r["target_count"] for r in history if not r["skipped"]),
            "optimizer_final_state_count":len(opt.state),"checkpoint":meta},history

def evaluate(model,name,cfg,tokenizer,records,prompts):
    probe=frozen_copy(model)
    before=model_digest(model)
    g=cfg["evaluation"]
    rows=[]
    rng=torch.get_rng_state().clone(); py_rng=random.getstate()
    for split in g["splits"]:
        for rec in records[split]:
            for i in range(1+g["samples_per_prompt"]):
                seed=ch27.rollout_seed({"seed":g["seed"]},rec.id,i)
                temp=g["sample_temperature"] if i else g["greedy_temperature"]
                result=generate_chat(probe,tokenizer,rec.messages,temperature=temp,seed=seed,top_k=None,
                         max_new_tokens=g["max_new_tokens"],tokenizer_path=path(cfg,"tokenizer"))
                require(result.prompt_ids==prompts[rec.id] and result.ids==result.prompt_ids+result.generated_ids,
                        "eval prompt identity")
                score=score_completion(tokenizer,result.generated_ids,rec.spec,stop_reason=result.stop_reason)
                rows.append({"model":name,"split":split,"id":rec.id,"language":rec.language,"group_id":rec.group_id,
                    "method":"greedy" if not i else "sample","sample_index":i,"seed":seed,"temperature":temp,
                    "top_k":None,"prompt_ids":list(result.prompt_ids),"generated_ids":list(result.generated_ids),
                    "text":result.text,"stop_reason":result.stop_reason,"utf8_valid":result.utf8_valid,**asdict(score)})
    require(torch.equal(rng,torch.get_rng_state()) and py_rng==random.getstate() and
            model_digest(model)==model_digest(probe)==before,"evaluation mutated RNG/model")
    return rows

def summarize_eval(rows,cfg):
    summaries=[]
    for name in ("control_sft","bootstrap","grpo"):
        for split in cfg["evaluation"]["splits"]:
            for method in ("greedy","sample"):
                subset=[r for r in rows if r["model"]==name and r["split"]==split and r["method"]==method]
                groups={}
                for r in subset: groups.setdefault(r["id"],[]).append(r["reward"])
                n=1 if method=="greedy" else cfg["evaluation"]["samples_per_prompt"]
                require(len(groups)==cfg["split_counts"][split] and all(len(xs)==n for xs in groups.values()),"eval coverage")
                correct=sum(r["reward"] for r in subset); counts=[sum(xs) for xs in groups.values()]
                summaries.append({"model":name,"split":split,"method":method,"attempts":len(subset),
                      "prompts":len(groups),"correct":correct,"reward_mean":correct/len(subset),
                      "mixed_groups":sum(0<x<n for x in counts) if method=="sample" else None,
                      "all_zero_groups":counts.count(0) if method=="sample" else None,
                      "all_one_groups":counts.count(n) if method=="sample" else None,
                      "reason_counts":dict(sorted(Counter(r["reason"] for r in subset).items()))})
    return summaries

def rl_training(policy,reference,cfg,tokenizer,records,output):
    g=cfg["grpo"]
    ref_sha=model_digest(reference)
    require(model_digest(policy)==ref_sha,"initial reference mismatch")
    trainer,opt=grpo_trainer(policy,reference,cfg)
    history,rounds,raw=[],[],[]
    for rnd in range(1,g["rounds"]+1):
        old=frozen_copy(policy)
        old_sha=model_digest(old)
        groups=collect_rollout_groups(old,tokenizer,records["train"],tokenizer_path=path(cfg,"tokenizer"),
                       seed=g["train_rollout_seed"],round_index=rnd,group_size=g["group_size"],
                       max_new_tokens=g["max_new_tokens"])
        stats=group_stats(groups)
        require(stats["samples"]==g["rollouts_per_round"] and
                tuple(x.record_id for x in groups)==tuple(r.id for r in records["train"]),"on-policy coverage")
        batches=[]
        for block in chunks(groups,g["batch_size_groups"]):
            batch=collate_rollout_groups(block,records["train"],tokenizer,max_context=policy.config.context_length,
                                           group_size=g["group_size"],max_new_tokens=g["max_new_tokens"])
            cached=cache_rollout_logprobs(batch,old,reference)
            batches.append(cached)
            for bi,group in enumerate(block):
                for gi,s in enumerate(group.samples):
                    n=len(s.generated_ids)
                    raw.append({"round":rnd,"id":group.record_id,"sample_index":gi,"seed":s.seed,
                         "prompt_ids":list(group.prompt_ids),"generated_ids":list(s.generated_ids),
                         "stop_reason":s.stop_reason,**asdict(s.reward),"old_model_sha256":old_sha,
                         "reference_model_sha256":ref_sha,
                         "old_logprobs":cached.old_logprobs[bi,gi,:n].tolist(),
                         "reference_logprobs":cached.reference_logprobs[bi,gi,:n].tolist()})
        start_updates,start_attempts=trainer.successful_steps,trainer.attempted_steps
        # fixing each round's sample and the old logp over two passes.
        for p in range(1,g["passes_per_round"]+1):
            for batch in batches:
                before=model_digest(policy)
                row=trainer.step(batch)
                after=model_digest(policy)
                if not row["updated"]: require(after==before,"skipped update changed weights")
                history.append({"round":rnd,"pass":p,"record_ids":list(batch.record_ids),
                                "model_sha256_before":before,"model_sha256_after":after,**row})
        reference_guard(reference,policy); reference_guard(old,policy)
        require(model_digest(old)==old_sha and model_digest(reference)==ref_sha,"old/reference mutated")
        summary={"round":rnd,**stats,"attempted_updates":trainer.attempted_steps-start_attempts,
                 "successful_updates":trainer.successful_steps-start_updates,"old_model_sha256":old_sha,
                 "terminal_model_sha256":model_digest(policy)}
        rounds.append(summary)
        print(f"GRPO round={rnd} reward={stats['correct']}/{stats['samples']} mixed={stats['mixed_groups']} "
              f"updates={summary['successful_updates']}/{summary['attempted_updates']}",flush=True)
    require(trainer.attempted_steps==g["potential_updates"] and len(raw)==g["rounds"]*g["rollouts_per_round"],"GRPO budget")
    meta=checkpoint(output,TERMINAL,policy,cfg,"grpo",ref_sha,trainer.successful_steps,trainer.attempted_steps)
    return {"reference_model_sha256":ref_sha,"rounds":rounds,"attempted_updates":trainer.attempted_steps,
            "successful_updates":trainer.successful_steps,"skipped_updates":trainer.attempted_steps-trainer.successful_steps,
            "skip_reasons":dict(Counter(r["skip_reason"] for r in history if not r["updated"])),
            "optimizer_final_state_count":len(opt.state),"checkpoint":meta},history,raw

def execute(output):
    cfg,c27,initial,reference,tokenizer,records,prompts,meta,raw27,plan,collate,fixed=prepare()
    random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    c,hc=control(initial,reference,cfg,tokenizer,records,raw27)
    print(f"control actual groups={c['groups']} skipped={c['attempted_updates']} success={c['successful_updates']}",flush=True)
    boot,hb=bootstrap(initial,cfg,records,plan,collate,fixed,output)
    frozen=frozen_copy(initial);policy=deepcopy(initial)
    grpo,hg,raw=rl_training(policy,frozen,cfg,tokenizer,records,output)
    require(model_digest(reference)==cfg["initial_model_sha256"] and
            model_digest(initial)==boot["checkpoint"]["model_sha256"],"reference/bootstrap mutated")
    require(c27["seed"]==cfg["evaluation"]["seed"] and all(c27["generation"][k]==cfg["evaluation"][k]
            for k in ("samples_per_prompt","max_new_tokens","sample_temperature","greedy_temperature","top_k")),"eval settings")
    # evaluating val for the first time after both stages are complete, not to select a weight.
    rows=[{**r,"model":"control_sft"} for r in raw27 if r["model"]=="sft"]
    rows.extend(evaluate(initial,"bootstrap",cfg,tokenizer,records,prompts))
    rows.extend(evaluate(policy,"grpo",cfg,tokenizer,records,prompts))
    summaries=summarize_eval(rows,cfg)
    pair={(r["model"],r["split"],r["method"]):r for r in summaries}
    deltas=[{"split":s,"method":m,"correct_delta":pair["grpo",s,m]["correct"]-pair["bootstrap",s,m]["correct"],
             "attempts":pair["grpo",s,m]["attempts"]} for s in ("train","val") for m in ("greedy","sample")]
    for name,rr in ((CONTROL_HISTORY,hc),(BOOT_HISTORY,hb),(GRPO_HISTORY,hg),(TRAIN_ROLLOUTS,raw),(EVAL_ROLLOUTS,rows)):
        ch27.write_rollouts(output/name,rr)
    report={"chapter":28,"status":"PASS","config_sha256":CONFIG_SHA256,"config":cfg,
            "model":initial.config.to_dict(),"parameters":sum(p.numel() for p in initial.parameters()),
            "environment":{"torch":str(torch.__version__),"device":"cpu","threads":torch.get_num_threads(),
                           "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
            "frozen_data":meta,"bootstrap_plan_sha256":digest(plan),"zero_signal_control":c,"bootstrap":boot,
            "grpo":grpo,"eval_summary":summaries,"grpo_minus_bootstrap":deltas,
            "comparison_control":"unchanged fixed-terminal bootstrap; CH27 SFT zero-update control separately reported",
            "artifacts":{name:file_meta(output/name) for name in FILES if name!=REPORT},
            "limitations":["No test tokenization or scoring, no generalization claim.",
                           "Bootstrap exposes only train gold answers; distinguish SFT from GRPO.",
                           "Final integer+EOS reward not reasoning trace grading.",
                           "Fixed budgets; no validation selection or hyperparameter search."]}
    write_json(output/REPORT,report)
    for r in summaries: print(f"{r['model']} {r['split']} {r['method']} {r['correct']}/{r['attempts']}")
    print("PASS CH28: real fixed-budget experiment; no test generation",flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    require(not any((args.output_dir/f).exists() for f in FILES),"CH28 output already exists; use fresh directory")
    execute(args.output_dir)

if __name__=="__main__": main()
