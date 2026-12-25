"""CH29: a fixed, closed evaluation of the five models; no updates and no selection from test."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import torch
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from run_ch25 import prepare as prepare_sft, open_sft_selected_checkpoint
from run_ch26 import select_epoch as select_dpo_epoch
import run_ch27 as ch27
from arabic_llm.chat_generation import generate_chat
from arabic_llm.chat_template import encode_prompt
from arabic_llm.rlvr_data import load_rlvr_splits
from arabic_llm.rlvr_reward import score_completion, run_reward_fixtures
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.dpo_checkpoint import DPOBinding, load_dpo_checkpoint
from arabic_llm.grpo_checkpoint import GRPOBinding, load_grpo_checkpoint

CONFIG = ROOT / "configs/evaluation/ch29.json"
CONFIG_SHA256 = "e19ea6a554467a14ab769427bf9cc7781ec2de6e9caad8a00277b065782cc171"
MODELS = ("base", "sft", "dpo", "bootstrap", "grpo")
SPLITS = ("train", "val", "test")
FILES = ("ch29_report.json", "ch29_rollouts.jsonl", "ch29_summary.csv")
ROW_FIELDS = frozenset(("model","split","id","group_id","language","operation","operands","expected",
    "method","sample_index","seed","temperature","top_k","prompt_ids","generated_ids","stop_reason",
    "text","utf8_valid","reward","reason","parsed"))
CH28_SHORT_FIELDS = ROW_FIELDS - {"operation","operands"}


def load_config():
    """Check every source of the pinned protocol before tokenizing any test."""
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH29 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for key, ref in cfg["references"].items():
        require(file_meta(ROOT / ref["path"])["sha256"] == ref["sha256"], f"CH29 dependency: {key}")
    c27 = ch27.load_config()
    require(all(cfg[k] == c27[k] for k in ("generation","seed","model","split_counts","device",
                 "precision","threads","reward_contract")), "CH29 historical protocol changed")
    require(cfg["budget"]["models"] == list(MODELS) and cfg["budget"]["splits"] == list(SPLITS)
            and cfg["budget"]["rollouts"] == len(MODELS)*sum(cfg["split_counts"].values())*5
            and cfg["budget"]["model_updates"] == 0, "CH29 frozen budget mismatch")
    return cfg


def path(cfg,key):
    return ROOT / cfg["references"][key]["path"]


def read_json(cfg,key):
    return json.loads(path(cfg,key).read_bytes())


def read_rows(cfg,key):
    return [json.loads(line) for line in path(cfg,key).read_text(encoding="utf-8").splitlines()]


def prepare_models(cfg):
    """Restore all the weights before test; the link comes from pinned outside reports, not from the weight file."""
    require(cfg == load_config(), "untrusted CH29 config supplied")
    r23,r25,r26,r28=(read_json(cfg,k) for k in ("base_report","sft_report","dpo_report","ch28_report"))
    c26,c28=read_json(cfg,"dpo_config"),read_json(cfg,"ch28_config")
    for r,chap,key in ((r23,23,"base_config"),(r25,25,"sft_config"),
                      (r26,26,"dpo_config"),(r28,28,"ch28_config")):
        require(r["chapter"]==chap and r["status"]=="PASS"
                and r["config_sha256"]==cfg["references"][key]["sha256"]
                and r["config"]==read_json(cfg,key),f"CH{chap} report identity")
    # reusing CH25 to restore CH23 with the historical link, then SFT once.
    prepared=prepare_sft()
    base,tokenizer=prepared["base_model"],prepared["tokenizer"]
    sft,opened25,_=open_sft_selected_checkpoint(path(cfg,"sft_checkpoint"),
                                  path(cfg,"sft_report"),prepared=prepared)
    require(prepared["base_report"]==r23 and opened25==r25,"CH25 historic lineage")
    profile=base.config
    sha25=model_digest(sft)
    require(model_digest(base)==r23["checkpoint"]["model_sha256"]
            and sha25==r25["checkpoint"]["model_sha256"],"base/SFT model hash")
    del prepared

    # the expected link for DPO is rebuilt from the pinned selection report and the loaded SFT origin.
    selected=r26["checkpoint"]
    epoch=select_dpo_epoch(r26["run"]["observations"],c26["epochs"])
    dref=c26["references"]
    expected26=DPOBinding(model_config=profile,tokenizer_sha256=cfg["references"]["tokenizer"]["sha256"],
        template_sha256=cfg["references"]["template"]["sha256"],
        dataset_manifest_sha256=dref["dataset_manifest"]["sha256"],
        dataset_fingerprint=r26["frozen_data"]["dataset_fingerprint"],
        sft_checkpoint_sha256=cfg["references"]["sft_checkpoint"]["sha256"],
        reference_model_sha256=sha25,dpo_config_sha256=cfg["references"]["dpo_config"]["sha256"],
        beta=c26["beta"],selected_epoch=epoch,selected_updates=selected["successful_updates"],
        selected_val_loss=r26["run"]["observations"][epoch]["val"]["mean_loss"])
    require(expected26.to_dict()==selected["binding"] and selected["selected_epoch"]==epoch
            and r26["initial_model_sha256"]==sha25
            and all(r26["reference"][k]==sha25 for k in
                 ("initial_model_sha256","terminal_model_sha256","selected_reload_model_sha256")),
            "DPO expected binding/source mismatch")
    dpo=load_dpo_checkpoint(path(cfg,"dpo_checkpoint"),expected26,tokenizer_path=path(cfg,"tokenizer"))
    models={"base":base,"sft":sft,"dpo":dpo}
    checkpoints={"base":r23["checkpoint"],"sft":r25["checkpoint"],"dpo":selected}
    # the CH28 chain: SFT -> Bootstrap -> GRPO.
    parent=sha25
    require(r28["model"]==profile.to_dict() and c28["initial_model_sha256"]==sha25
            and r28["frozen_data"]["fingerprint"]==c28["dataset_fingerprint"]
            and r28["bootstrap"]["initial_model_sha256"]==sha25,"CH28 original model/data")
    for stage in ("bootstrap","grpo"):
        stage_report=r28[stage]
        c=stage_report["checkpoint"]
        expected=GRPOBinding(model_config=profile,
            tokenizer_sha256=cfg["references"]["tokenizer"]["sha256"],
            template_sha256=cfg["references"]["template"]["sha256"],
            dataset_manifest_sha256=cfg["references"]["dataset_manifest"]["sha256"],
            dataset_fingerprint=c28["dataset_fingerprint"],
            sft_checkpoint_sha256=cfg["references"]["sft_checkpoint"]["sha256"],
            config_sha256=cfg["references"]["ch28_config"]["sha256"],stage=stage,
            parent_model_sha256=parent,reference_model_sha256=parent,
            successful_updates=stage_report["successful_updates"],attempted_updates=stage_report["attempted_updates"])
        require(expected.to_dict()==c["binding"],"CH28 expected binding mismatch")
        if stage=="grpo":
            require(stage_report["reference_model_sha256"]==parent,"GRPO bootstrap reference mismatch")
        models[stage]=load_grpo_checkpoint(path(cfg,stage+"_checkpoint"),expected,
                                          tokenizer_path=path(cfg,"tokenizer"))
        checkpoints[stage]=c
        parent=model_digest(models[stage])
        require(parent==c["model_sha256"],"CH28 model digest mismatch")
    info={}
    require(tuple(models)==MODELS and torch.get_num_threads()==cfg["threads"]
            and torch.are_deterministic_algorithms_enabled(),"CH29 runtime contract")
    ptrs=set()
    for name,model in models.items():
        c=checkpoints[name]
        meta=file_meta(path(cfg,name+"_checkpoint"))
        require(meta["sha256"]==c["sha256"]==cfg["references"][name+"_checkpoint"]["sha256"]
                and meta["bytes"]==c["bytes"],"checkpoint source bytes mismatch")
        require(model.config==profile and model.config.vocab_size==cfg["model"]["vocab_size"]
                and model.config.context_length==cfg["model"]["context_length"]
                and sum(p.numel() for p in model.parameters())==cfg["model"]["parameters"]
                and all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
                "model topology or precision differs")
        own_ptrs={p.untyped_storage().data_ptr() for p in model.parameters()}
        require(not (ptrs & own_ptrs),"model storage aliased")
        ptrs.update(own_ptrs)
        model.requires_grad_(False).eval()
        ch27.guard_model(model,c["model_sha256"])
        report_key=name+"_report" if name in ("base","sft","dpo") else "ch28_report"
        info[name]={"model_sha256_before":c["model_sha256"],"checkpoint_sha256":meta["sha256"],
             "checkpoint_bytes":meta["bytes"],"checkpoint_path":cfg["references"][name+"_checkpoint"]["path"],
             "source_report_sha256":cfg["references"][report_key]["sha256"],"binding":c["binding"],
             "parameter_count":sum(p.numel() for p in model.parameters()),"frozen":True,"eval_mode":True}
    return models,info,tokenizer


def encode_records(cfg,tokenizer,records):
    prompts={}
    for rec in records:
        require(rec.id not in prompts,"duplicate prompt ID")
        encoded=encode_prompt(tokenizer,rec.messages,max_tokens=cfg["model"]["context_length"])
        require(len(encoded.ids)+cfg["generation"]["max_new_tokens"]<=cfg["model"]["context_length"],
                "prompt violates full generation budget")
        prompts[rec.id]=tuple(encoded.ids)
    return prompts


def probe_model(cfg,name,model,tokenizer,records,prompts,expected_sha):
    """Real generation only; the prompt, the limits and the seeds are fixed, with no reselection of the model."""
    ch27.guard_model(model,expected_sha)
    rng,py_rng=torch.get_rng_state().clone(),random.getstate()
    g=cfg["generation"]
    rows=[]
    for split,recs in records.items():
        for rec in recs:
            for i in range(1+g["samples_per_prompt"]):
                seed=ch27.rollout_seed(cfg,rec.id,i)
                temp=g["sample_temperature"] if i else g["greedy_temperature"]
                result=generate_chat(model,tokenizer,rec.messages,seed=seed,temperature=temp,top_k=None,
                                     max_new_tokens=g["max_new_tokens"],tokenizer_path=path(cfg,"tokenizer"))
                require(result.prompt_ids==prompts[rec.id]
                        and result.ids==result.prompt_ids+result.generated_ids,"prompt/completion framing")
                reward=score_completion(tokenizer,result.generated_ids,rec.spec,stop_reason=result.stop_reason)
                require(reward.expected==rec.expected and reward.reward in (0,1)
                        and reward.reason in ch27.REASONS,"reward contract")
                rows.append({"model":name,"split":split,"id":rec.id,"group_id":rec.group_id,
                    "language":rec.language,"operation":rec.spec.operation,"operands":list(rec.spec.operands),
                    "expected":rec.expected,"method":"sample" if i else "greedy","sample_index":i,
                    "seed":seed,"temperature":temp,"top_k":None,"prompt_ids":list(result.prompt_ids),
                    "generated_ids":list(result.generated_ids),"stop_reason":result.stop_reason,
                    "text":result.text,"utf8_valid":result.utf8_valid,"reward":reward.reward,
                    "reason":reward.reason,"parsed":reward.parsed})
    require(torch.equal(rng,torch.get_rng_state()) and py_rng==random.getstate(),"global RNG mutated")
    ch27.guard_model(model,expected_sha)
    return rows


def row_key(row):
    return row["model"],row["id"],row["sample_index"]


def index_rows(rows):
    result={}
    for r in rows:
        k=row_key(r)
        require(k not in result,"duplicate rollout")
        result[k]=r
    return result


def check_historical_parity(new,old27,old28,*,expected_rows=800):
    """Before the first test forward: the earlier generations must match exactly in their shared fields."""
    # control_sft in CH28 is a copy of the same SFT lines in CH27.
    new_map=index_rows(new)
    old=index_rows(old27)
    alias=index_rows([{**r,"model":"sft"} for r in old28 if r["model"]=="control_sft"])
    require(alias=={k:r for k,r in old.items() if k[0]=="sft"},"CH28 SFT alias differs")
    unique28=[r for r in old28 if r["model"]!="control_sft"]
    unique_map=index_rows(unique28)
    require(not (old.keys() & unique_map.keys()),"historical models overlap")
    old.update(unique_map)
    require(len(old)==len(new_map)==expected_rows and old.keys()==new_map.keys(),"historical coverage")
    count=Counter()
    for k,r in new_map.items():
        prior=old[k]
        fields=CH28_SHORT_FIELDS if k[0] in ("bootstrap","grpo") else ROW_FIELDS
        require(set(r)==ROW_FIELDS and set(prior)==fields,"historical row schema")
        require(all(r[f]==prior[f] for f in fields),f"historical output drift: {k}")
        count[k[0]]+=1
    return {"checked_rows":len(old),"matched_rows":len(old),"all_exact":True,
            "by_model":dict(sorted(count.items())),"ch28_sft_alias_rows":len(alias),
            "comparison":"Every historical field exact; operation/operands absent in CH28 bootstrap and GRPO rows, recomputed from same frozen record in CH29."}


def summary_rows(rows,cfg):
    result=[]
    for name in MODELS:
        for split in SPLITS:
            for method in ("greedy","sample"):
                subset=[r for r in rows if r["model"]==name and r["split"]==split and r["method"]==method]
                per_id={}
                for r in subset: per_id.setdefault(r["id"],[]).append(r["reward"])
                n=1 if method=="greedy" else cfg["generation"]["samples_per_prompt"]
                require(len(per_id)==cfg["split_counts"][split] and all(len(v)==n for v in per_id.values()),
                        "summary coverage mismatch")
                hits=sum(r["reward"] for r in subset)
                reasons=Counter(r["reason"] for r in subset)
                groups=[sum(v) for v in per_id.values()] if method=="sample" else []
                result.append({"model":name,"split":split,"method":method,"prompts":len(per_id),
                    "attempts":len(subset),"correct":hits,"reward_mean":hits/len(subset),
                    **{"reason_"+reason:reasons[reason] for reason in ch27.REASONS},
                    "mixed_groups":sum(0<c<n for c in groups),"all_zero_groups":groups.count(0),
                    "all_one_groups":sum(c==n for c in groups)})
    return result

def execute(output):
    cfg=load_config()
    models,meta,tokenizer=prepare_models(cfg)
    data=load_rlvr_splits(ROOT) # check the schema and the fingerprints; no tokenizing of test here.
    c27,r27=read_json(cfg,"ch27_config"),read_json(cfg,"ch27_report")
    require(r27["config"]==c27 and r27["status"]=="PASS"
            and r27["frozen_data"]["fingerprint"]==data.fingerprint
            and r27["frozen_data"]["split_fingerprints"]==dict(data.split_fingerprints)
            and {s:len(v) for s,v in data.splits.items()}==cfg["split_counts"],"data identity")
    train_val={s:data.splits[s] for s in ("train","val")}
    prompts=encode_records(cfg,tokenizer,[r for rs in train_val.values() for r in rs])
    require(digest(prompts)==r27["frozen_data"]["prompt_plan_sha256"],"historical prompt bytes changed")
    fixtures=run_reward_fixtures()
    require(len(fixtures)>=24 and all(f["passed"] for f in fixtures),"reward fixture failure")
    rows=[]
    for name,model in models.items():
        rows.extend(probe_model(cfg,name,model,tokenizer,train_val,prompts,meta[name]["model_sha256_before"]))
    parity=check_historical_parity(rows,read_rows(cfg,"ch27_rollouts"),read_rows(cfg,"ch28_eval_rollouts"),
                                  expected_rows=cfg["budget"]["historical_train_val_rollouts"])
    print(f"PASS preflight: five models, {parity['matched_rows']} historical rows; opening test now",flush=True)
    # execution reaches tokenizing test only after all the weights, the data and the match are checked.
    test=tuple(data.splits["test"])
    test_prompts=encode_records(cfg,tokenizer,test)
    require(not prompts.keys() & test_prompts.keys(),"test ID leakage")
    prompts.update(test_prompts)
    for name,model in models.items():
        rows.extend(probe_model(cfg,name,model,tokenizer,{"test":test},test_prompts,
                                meta[name]["model_sha256_before"]))
    require(len(rows)==cfg["budget"]["rollouts"]==len(index_rows(rows))
            and len([r for r in rows if r["split"]=="test"])==cfg["budget"]["test_rollouts"],"full rollout budget")
    lookup={r.id:(s,r) for s in SPLITS for r in data.splits[s]}
    require(len({ch27.rollout_seed(cfg,rid,i) for rid in lookup for i in range(5)})==len(lookup)*5,"seed collision")
    for r in rows:
        split,rec=lookup[r["id"]]
        require(r["split"]==split and r["prompt_ids"]==list(prompts[rec.id])
                and r["seed"]==ch27.rollout_seed(cfg,rec.id,r["sample_index"])
                and r["expected"]==rec.expected and r["language"]==rec.language
                and r["group_id"]==rec.group_id and r["operation"]==rec.spec.operation
                and r["operands"]==list(rec.spec.operands),"rollout plan mismatch")
        check=score_completion(tokenizer,r["generated_ids"],rec.spec,stop_reason=r["stop_reason"])
        require(asdict(check)=={k:r[k] for k in ("expected","reward","reason","parsed")},"reward recompute mismatch")
    for name,model in models.items():
        before=meta[name]["model_sha256_before"]
        ch27.guard_model(model,before)
        require(file_meta(path(cfg,name+"_checkpoint"))["sha256"]==meta[name]["checkpoint_sha256"],"checkpoint file changed")
        meta[name].update(model_sha256_after=model_digest(model),gradients_absent=True,
                          python_rng_unchanged=True,torch_rng_unchanged=True,checkpoint_file_unchanged=True)
    require(cfg==load_config(),"source drift during evaluation")
    ordered=sorted(rows,key=lambda r:(MODELS.index(r["model"]),SPLITS.index(r["split"]),r["id"],r["sample_index"]))
    summaries=summary_rows(ordered,cfg)
    from arabic_llm.eval_metrics import summarize_comparison
    prompt_meta=[{"id":r.id,"split":s,"language":r.language,"group_id":r.group_id}
                 for s in SPLITS for r in data.splits[s]]
    m=cfg["metrics"]
    metrics=summarize_comparison(ordered,expected_prompts=prompt_meta,model_names=MODELS,
        samples_per_prompt=cfg["generation"]["samples_per_prompt"],contrasts=tuple(map(tuple,m["contrasts"])),
        bootstrap_replicates=m["bootstrap_replicates"],bootstrap_seed=m["bootstrap_seed"])
    report={"chapter":29,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
        "environment":{"torch":str(torch.__version__),"device":"cpu","dtype":"float32",
                       "threads":torch.get_num_threads(),"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
        "frozen_data":{"fingerprint":data.fingerprint,"split_fingerprints":dict(data.split_fingerprints),
             "counts":{s:len(data.splits[s]) for s in SPLITS},"encoded_prompt_counts":{s:len(data.splits[s]) for s in SPLITS},
             "prompt_plan_sha256":digest(prompts),"historical_prompt_plan_sha256":r27["frozen_data"]["prompt_plan_sha256"],
             "max_prompt_tokens":max(map(len,prompts.values())),"test_tokens_encoded":sum(map(len,test_prompts.values())),
             "test_model_evaluations":cfg["budget"]["test_rollouts"],"test_training_updates":0,
             "instruction_test_model_evaluations":0,"preference_test_model_evaluations":0,
             "pretraining_test_model_evaluations":0},
        "historical_parity":parity,"test_gate":{"all_models_preloaded":True,"prior_references_verified":True,
             "historical_parity_before_test_encoding":True,"test_opened_after_gate":True,"selected_from_test":False},
        "models":meta,"reward_fixtures":fixtures,
        "budget":{"rollouts":len(ordered),"greedy":sum(r["method"]=="greedy" for r in ordered),
             "sample":sum(r["method"]=="sample" for r in ordered),"test_rollouts":sum(r["split"]=="test" for r in ordered),
             "model_updates":0},"summaries":summaries,"metrics":metrics,"handoff":cfg["handoff"],
        "limitations":["Tiny arithmetic benchmark: only 8 held-out prompts in 4 bilingual groups.",
                "Neither more samples nor cluster bootstrap increases the number of independent test tasks.",
                "Final-answer integer+EOS verification measures neither reasoning traces nor broad language ability.",
                "Train accuracy may reflect direct answer memorization; no train/val/test pooling.",
                "GRPO handoff is chronological and fixed before test. No checkpoint selected on test.",
                "Only CH27 RLVR test is opened for model scoring; no tuning or training."]}
    output.mkdir(parents=True,exist_ok=True)
    ch27.write_rollouts(output/FILES[1],ordered)
    write_csv(output/FILES[2],summaries)
    report["artifacts"]={f:file_meta(output/f) for f in FILES[1:]}
    write_json(output/FILES[0],report)
    for r in summaries: print(f"{r['model']:9s} {r['split']:5s} {r['method']:6s}: {r['correct']}/{r['attempts']}",flush=True)
    print(f"PASS CH29: {len(rows)} real generations, {report['budget']['test_rollouts']} test, no updates",flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=p.parse_args()
    require(not any((args.output_dir/f).exists() for f in FILES),"CH29 outputs already exist; use fresh directory")
    execute(args.output_dir)

if __name__=="__main__": main()
