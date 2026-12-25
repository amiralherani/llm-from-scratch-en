"""CH39: real teaching alignment CH38 -> SFT -> DPO, without changing the vocabulary."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from .adamw import ReferenceAdamW
from .capstone_inference import configure_cpu_runtime
from .ch38_data import prepare_ch38_data
from .ch38_train import build_plan as build_base_plan, restore_model
from .chat_batch import collate_chat_encodings
from .chat_template import encode_chat, decode_chat, template_manifest
from .dpo import DPOTrainer, evaluate_dpo
from .dpo_checkpoint import DPOBinding, save_dpo_checkpoint, load_dpo_checkpoint
from .lr_schedule import WarmupCosineSchedule
from .model_config import ModelConfig
from .preference_data import collate_preference_records
from .sft import SFTTrainer, evaluate_sft, make_sft_labels
from .sft_checkpoint import SFTBinding, save_sft_checkpoint, load_sft_checkpoint, model_digest

ROOT=Path(__file__).resolve().parents[2]
CONFIG_REL=Path("configs/capstone/ch39_training.json")
BASE_REL=Path("artifacts/ch38")
BASE_CKPT_SHA="32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02"
BASE_MODEL_SHA="02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d"
BASE_REPORT_SHA="8b3f7281960c67f272c35c7e20f74c2215b9b5b6d008717fd22f06ebb80c52ea"
MODEL_CONFIG_SHA="70eb31554ef859f90671436335f4234e27a9742ff9c2d9a4959d9838a1783500"
TOKENIZER_SHA="fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c"
STAGES=("sft","dpo")
CHECKPOINTS={s:s+".ckpt" for s in STAGES}
REPORT="training_report.json"
TIMING="training_timing.json"
BASELINE="baseline_evaluation.json"
HYPER={
    "sft":{"epochs":6,"batch_size":2,"accumulation_steps":2,"seed":3901,"order_seed":3902,
           "peak_lr":0.0008,"min_lr":0.00008,"warmup_steps":5,"max_grad_norm":1.0},
    "dpo":{"epochs":4,"batch_size":2,"accumulation_steps":2,"seed":3903,"order_seed":3904,
           "peak_lr":0.00015,"min_lr":0.000015,"warmup_steps":3,"max_grad_norm":0.5,"beta":0.15},
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")

def digest(value):
    return sha256(canonical(value)).hexdigest()

def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")
    with Path(path).open("xb") as fd:
        fd.write(raw)

def verified_json(path,expected_sha):
    raw=Path(path).read_bytes()
    require(sha256(raw).hexdigest()==expected_sha,f"frozen dependency mismatch: {path.name}")
    return json.loads(raw)

def chunks(rows,size):
    require(type(size) is int and size>=1,"invalid chunk size")
    return tuple(tuple(rows[i:i+size]) for i in range(0,len(rows),size))

def make_order(ids,epoch,seed,batch_size,accumulation):
    require(len(ids)==len(set(ids)) and ids,"unique nonempty record IDs required")
    order=list(ids)
    random.Random(seed+epoch).shuffle(order)
    windows=chunks(chunks(order,batch_size),accumulation)
    require(Counter(i for w in windows for b in w for i in b)==Counter(ids),"coverage")
    return windows

def load_ch39_base(root=ROOT):
    """Restoring the original CH38 by a plan that is derived again."""
    root=Path(root); bundle=root/BASE_REL
    configure_cpu_runtime()
    report=verified_json(bundle/"training_report.json",BASE_REPORT_SHA)
    require(report["checkpoint_sha256"]==BASE_CKPT_SHA and report["final_model_sha256"]==BASE_MODEL_SHA,"wrong CH38 lineage")
    verified_json(bundle/"model_config.json",MODEL_CONFIG_SHA)
    require(file_sha(bundle/"tokenizer.json")==TOKENIZER_SHA,"wrong tokenizer")
    with TemporaryDirectory(prefix="ch39_base_data_") as folder:
        temp=Path(folder)
        prepared=prepare_ch38_data(temp,root=root)
        plan=build_base_plan(prepared,root=root)
        require(plan.binding.to_dict()==report["binding"],"CH38 plan/report mismatch")
        for name in ("tokenizer.json","model_config.json","data_manifest.json"):
            require((temp/name).read_bytes()==(bundle/name).read_bytes(),f"CH38 rebuilt dependency {name}")
        restored=restore_model(plan,bundle/"terminal.ckpt",expected_sha256=BASE_CKPT_SHA)
        model=restored.engine.model
        discarded=len(restored.engine.optimizer.state)
    require(model_digest(model)==BASE_MODEL_SHA,"wrong CH38 tensor digest")
    tokenizer=model.config.validate_tokenizer(bundle/"tokenizer.json")
    return model,tokenizer,{"stage":"base","model_sha256":BASE_MODEL_SHA,"checkpoint_sha256":BASE_CKPT_SHA,
        "tokenizer_sha256":TOKENIZER_SHA,"discarded_pretraining_optimizer_states":discarded,
        "parameters":sum(p.numel() for p in model.parameters())}

def prepare(root=ROOT):
    """Tokenizing train/val only; no token or score from the test set."""
    from .ch39_data import load_ch39_data
    root=Path(root)
    configure_cpu_runtime()
    data=load_ch39_data(root)
    profile=ModelConfig.from_dict(verified_json(root/BASE_REL/"model_config.json",MODEL_CONFIG_SHA))
    tok_path=root/BASE_REL/"tokenizer.json"
    require(file_sha(tok_path)==data.tokenizer_sha256==TOKENIZER_SHA,"tokenizer substitution")
    tok=profile.validate_tokenizer(tok_path)
    require(profile.context_length==256 and profile.vocab_size==1024,"wrong profile")
    template=template_manifest(tok)
    raw_sets={"sft":data.sft,"dpo":data.preferences}
    prepared={}; frozen={}
    for stage in STAGES:
        h=HYPER[stage]
        records={s:tuple(raw_sets[stage][s]) for s in ("train","val")}
        require(all(records.values()),"empty split")
        byid={r.id:r for rows in records.values() for r in rows}
        require(len(byid)==sum(map(len,records.values())),"duplicate record ID")
        if stage=="sft":
            enc={}
            for rid,r in byid.items():
                ce=encode_chat(tok,r.messages,max_tokens=profile.context_length)
                require(decode_chat(tok,ce.ids,max_tokens=profile.context_length)==r.messages,"SFT roundtrip")
                enc[rid]=ce
            def batch(rids):
                b=collate_chat_encodings(tuple(enc[i] for i in rids),vocab_size=profile.vocab_size,
                                         max_context=profile.context_length,tokenizer=tok)
                labels=make_sft_labels(b)
                require(torch.equal(labels.ne(-100),b.assistant_candidate_mask),"assistant-only mask")
                for j,i in enumerate(rids):
                    ce=enc[i]
                    expected=[r=="assistant" and k in ("content","eos") for r,k in zip(ce.token_roles[1:],ce.token_kinds[1:])]
                    actual=b.assistant_candidate_mask[j].tolist()
                    require(actual[:len(expected)]==expected and not any(actual[len(expected):]),"assistant mask provenance")
                return b
            def stats(batches):
                return {"examples":sum(b.input_ids.shape[0] for b in batches),
                        "assistant_targets":sum(b.assistant_candidate_count for b in batches),
                        "valid_targets":sum(b.target_count for b in batches)}
        else:
            def batch(rids):
                return collate_preference_records(tuple(byid[i] for i in rids),tok,max_context=profile.context_length)
            def stats(batches):
                return {"pairs":sum(b.pair_count for b in batches),
                        "chosen_targets":sum(b.chosen.assistant_candidate_count for b in batches),
                        "rejected_targets":sum(b.rejected.assistant_candidate_count for b in batches)}
        ids={s:tuple(r.id for r in rows) for s,rows in records.items()}
        fixed={s:tuple(batch(mb) for mb in chunks(rids,h["batch_size"])) for s,rids in ids.items()}
        fixed_stats={s:stats(bs) for s,bs in fixed.items()}
        ep_batches,ep_specs=[],[]
        for epoch in range(1,h["epochs"]+1):
            order=make_order(ids["train"],epoch,h["order_seed"],h["batch_size"],h["accumulation_steps"])
            batches=tuple(tuple(batch(mb) for mb in window) for window in order)
            specs=[{"window":j,"microbatch_record_ids":[list(mb) for mb in w],**stats(bs)}
                   for j,(w,bs) in enumerate(zip(order,batches),1)]
            require(stats([b for w in batches for b in w])==fixed_stats["train"],"epoch coverage")
            ep_batches.append(batches)
            ep_specs.append({"epoch":epoch,"windows":specs})
        n=sum(len(w) for w in ep_batches)
        require(n>h["warmup_steps"],"warmup exceeds budget")
        fingerprint=digest({s:[r.to_dict() for r in rows] for s,rows in records.items()})
        frozen[stage]={"dataset_fingerprint":fingerprint,"observation_per_pass":fixed_stats,
                       "record_counts":{s:len(rows) for s,rows in records.items()},
                       "planned_updates":n,"plan_sha256":digest(ep_specs),"data_plan":ep_specs}
        prepared[stage]={"batches":tuple(ep_batches),"fixed":fixed}
    cfg={"chapter":39,"version":1,"status":"frozen_before_alignment","selection":"fixed_terminal_epoch_only",
         "base":{"checkpoint_sha256":BASE_CKPT_SHA,"model_sha256":BASE_MODEL_SHA,
                 "model_config_sha256":MODEL_CONFIG_SHA,"training_report_sha256":BASE_REPORT_SHA},
         "data":{"config_sha256":data.config_sha256,"manifest_sha256":data.manifest_sha256,
                 "tokenizer_sha256":TOKENIZER_SHA,"train_and_val_only":True},
         "evaluation_protocol_sha256":file_sha(root/"configs/capstone/ch39_evaluation.json"),
         "template":template,"template_sha256":digest(template),"geometry":profile.to_dict(),
         "runtime":{"device":"cpu","dtype":"float32","threads":1,"deterministic_algorithms":True},
         "optimizer":{"name":"ReferenceAdamW","betas":[0.9,0.999],"eps":1e-8,"weight_decay":0.01,
                      "fresh_for_each_stage":True},
         "hyperparameters":deepcopy(HYPER),"plans":frozen,
         "policy":"DPO policy and separately frozen reference begin at exact terminal SFT weights; no eval tokenization or score in training; no optimizer resumption"}
    return cfg,prepared,tok,profile

def freeze_config(root=ROOT):
    root=Path(root)
    cfg,_,_,_=prepare(root)
    dest=root/CONFIG_REL
    dest.parent.mkdir(parents=True,exist_ok=True)
    write_json(dest,cfg)
    return file_sha(dest)

def bound_plan(root=ROOT):
    root=Path(root)
    cfg,prepared,tok,profile=prepare(root)
    path=root/CONFIG_REL
    require(json.loads(path.read_bytes())==cfg,"CH39 frozen plan or config drift")
    return cfg,prepared,tok,profile,file_sha(path)

def make_binding(stage,cfg,config_sha,profile,last,parent_sha,ref_sha=None):
    common={"model_config":profile,"tokenizer_sha256":TOKENIZER_SHA,"template_sha256":cfg["template_sha256"],
            "dataset_manifest_sha256":cfg["data"]["manifest_sha256"],
            "dataset_fingerprint":cfg["plans"][stage]["dataset_fingerprint"],
            "selected_epoch":last["epoch"],"selected_updates":last["successful_updates"]}
    if stage=="sft":
        return SFTBinding(**common,base_checkpoint_sha256=parent_sha,sft_config_sha256=config_sha,
                          selected_val_nll=float(last["val"]["mean_nll"]))
    return DPOBinding(**common,sft_checkpoint_sha256=parent_sha,reference_model_sha256=ref_sha,
                      dpo_config_sha256=config_sha,beta=HYPER["dpo"]["beta"],
                      selected_val_loss=float(last["val"]["mean_loss"]))

def check_reference(reference,policy):
    require(not any(p.requires_grad or p.grad is not None for p in reference.parameters()),"reference gradients")
    require(not any(m.training for m in reference.modules()),"reference eval mode")
    require(all(p.requires_grad for p in policy.parameters()),"trainable policy")
    ptrs={p.untyped_storage().data_ptr() for p in reference.parameters()}
    require(not any(p.untyped_storage().data_ptr() in ptrs for p in policy.parameters()),"shared reference/policy storage")

def load_ch39_aligned(stage,root=ROOT,artifact_dir=None):
    """Load a given weight from the report and the independent plan, not a binding from the weight container itself."""
    require(stage in STAGES,"unknown aligned stage")
    root=Path(root); out=Path(artifact_dir) if artifact_dir else root/"artifacts/ch39"
    cfg,_,tok,profile,config_sha=bound_plan(root)
    report=json.loads((out/REPORT).read_bytes())
    require(report["status"]=="PASS" and report["config_sha256"]==config_sha
            and report["base"]["model_sha256"]==BASE_MODEL_SHA,"training report lineage/config")
    tok_path=root/BASE_REL/"tokenizer.json"
    def get(s,parent,reference=None):
        r=report[s]; ck=r["checkpoint"]; last=r["observations"][-1]
        require(last["epoch"]==HYPER[s]["epochs"] and last["successful_updates"]==cfg["plans"][s]["planned_updates"]
                and r["parent_checkpoint_sha256"]==parent,"stage terminal/parent mismatch")
        b=make_binding(s,cfg,config_sha,profile,last,parent,reference)
        require(b.to_dict()==ck["binding"] and ck["filename"]==CHECKPOINTS[s],"independent binding mismatch")
        path=out/ck["filename"]
        require(file_sha(path)==ck["sha256"] and path.stat().st_size==ck["bytes"],"stage checkpoint mismatch")
        load=load_sft_checkpoint if s=="sft" else load_dpo_checkpoint
        model=load(path,b,tokenizer_path=tok_path)
        require(model_digest(model)==ck["model_sha256"],"stage model digest mismatch")
        return model,{"stage":s,"model_sha256":ck["model_sha256"],"checkpoint_sha256":ck["sha256"],
                      "tokenizer_sha256":TOKENIZER_SHA,"training_config_sha256":config_sha,
                      "parameters":sum(p.numel() for p in model.parameters())}
    sft,sft_meta=get("sft",BASE_CKPT_SHA)
    if stage=="sft":
        return sft,tok,sft_meta
    model,meta=get("dpo",sft_meta["checkpoint_sha256"],sft_meta["model_sha256"])
    require(report["dpo"]["reference_model_sha256"]==sft_meta["model_sha256"]
            and report["dpo"]["initial_model_sha256"]==sft_meta["model_sha256"]
            and report["dpo"]["reference_unchanged"] is True,"DPO reference lineage")
    return model,tok,meta

def train_stage(stage,model,cfg,config_sha,prepared,profile,out,parent_sha,reference=None):
    start=perf_counter()
    h=HYPER[stage]; plan=cfg["plans"][stage]
    require(model.config==profile,"model geometry drift")
    random.seed(h["seed"]); torch.manual_seed(h["seed"])
    optimizer=ReferenceAdamW(model.parameters(),lr=h["peak_lr"],betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
    require(not optimizer.state,"optimizer not fresh")
    schedule=WarmupCosineSchedule(plan["planned_updates"],h["warmup_steps"],h["peak_lr"],h["min_lr"])
    kwargs={"accumulation_steps":h["accumulation_steps"],"max_grad_norm":h["max_grad_norm"]}
    initial=model_digest(model)
    ref_initial=None
    if stage=="sft":
        trainer=SFTTrainer(model,optimizer,schedule,**kwargs)
        def evaluate(m,bs):
            return asdict(evaluate_sft(m,bs))
        count_key="target_count"; spec_key="assistant_targets"
    else:
        check_reference(reference,model)
        ref_initial=model_digest(reference)
        require(ref_initial==initial,"reference/policy initial weights differ")
        trainer=DPOTrainer(model,reference,optimizer,schedule,beta=h["beta"],**kwargs)
        def evaluate(m,bs):
            return asdict(evaluate_dpo(m,reference,bs,beta=h["beta"]))
        count_key="pair_count"; spec_key="pairs"
    history=[]; observations=[]
    def observe(ep):
        o={"epoch":ep,"attempted_windows":trainer.attempted_windows,"successful_updates":trainer.completed_updates,
             "train":evaluate(model,prepared["fixed"]["train"]),"val":evaluate(model,prepared["fixed"]["val"])}
        if stage=="dpo" and ep==0:
            for s in ("train","val"):
                m=o[s]
                require(abs(m["mean_loss"]-math.log(2))<1e-6 and m["accuracy"]==0.5 and m["mean_margin"]==0.0,
                        "DPO identical-reference baseline must be log(2), zero margin, ties")
        return o
    observations.append(observe(0))
    require(initial==model_digest(model),"diagnostics mutated model")
    for ep,(spec,windows) in enumerate(zip(plan["data_plan"],prepared["batches"]),1):
        for info,batches in zip(spec["windows"],windows):
            w=asdict(trainer.train_window(batches))
            require(w[count_key]==info[spec_key],"window target/pair count drift")
            require(not w["skipped"],f"{stage} numeric skip at epoch {ep}, window {info['window']}")
            history.append({"epoch":ep,"window":info["window"],"microbatch_record_ids":info["microbatch_record_ids"],**w})
        o=observe(ep); observations.append(o)
        metric="mean_nll" if stage=="sft" else "mean_loss"
        print(f"{stage.upper()} epoch={ep}/{h['epochs']} updates={trainer.completed_updates} train={o['train'][metric]:.7f} val={o['val'][metric]:.7f}",flush=True)
        require(trainer.completed_updates==sum(len(x) for x in prepared["batches"][:ep]),"epoch update coverage")
    last=observations[-1]
    require(trainer.completed_updates==trainer.attempted_windows==plan["planned_updates"],"fixed budget incomplete")
    binding=make_binding(stage,cfg,config_sha,profile,last,parent_sha,ref_initial)
    path=out/CHECKPOINTS[stage]
    if stage=="sft":
        save_sft_checkpoint(path,model,binding)
    else:
        check_reference(reference,model)
        require(model_digest(reference)==ref_initial,"DPO reference mutated")
        save_dpo_checkpoint(path,model,binding)
    checkpoint={"filename":path.name,"sha256":file_sha(path),"bytes":path.stat().st_size,
                "model_sha256":model_digest(model),"binding":binding.to_dict(),
                "weights_only":True,"resumable_training":False,"selection":"terminal_only"}
    report={"initial_model_sha256":initial,"parent_checkpoint_sha256":parent_sha,"checkpoint":checkpoint,
            "reference_model_sha256":ref_initial,"reference_unchanged":stage=="dpo",
            "fresh_optimizer_initial_states":0,"optimizer_final_states":len(optimizer.state),
            "planned_updates":plan["planned_updates"],"successful_updates":trainer.completed_updates,
            "attempted_windows":trainer.attempted_windows,"skipped_windows":0,
            "observations":observations,"windows":history,
            "seen_assistant_targets" if stage=="sft" else "seen_pairs":sum(row[count_key] for row in history)}
    if stage=="dpo":
        report["seen_chosen_targets"]=sum(w["chosen_targets"] for ep in plan["data_plan"] for w in ep["windows"])
        report["seen_rejected_targets"]=sum(w["rejected_targets"] for ep in plan["data_plan"] for w in ep["windows"])
    return report,binding,perf_counter()-start

def check_baseline(path, config_sha, cfg=None):
    """A pinned run gate; we do not read the test metrics or use them for selection."""
    raw=Path(path).read_bytes()
    meta=json.loads(raw)
    require(meta.get("stage")=="base" and meta.get("model_sha256")==BASE_MODEL_SHA
            and meta.get("training_config_sha256")==config_sha,"missing or mismatched pretraining baseline evidence")
    require(meta.get("status")=="PASS" and meta.get("checkpoint_sha256")==BASE_CKPT_SHA
            and meta.get("tokenizer_sha256")==TOKENIZER_SHA,"baseline status or lineage")
    if cfg is not None:
        require(meta.get("data_manifest_sha256")==cfg["data"]["manifest_sha256"] and
                meta.get("evaluation_plan_sha256")==cfg["evaluation_protocol_sha256"],"baseline plan or data mismatch")
    return sha256(raw).hexdigest()

def run_alignment(output,root=ROOT,baseline_path=None):
    """The two final weights only; the later weights have the same structure and tokenizer."""
    root=Path(root); output=Path(output)
    require(not any((output/name).exists() for name in (*CHECKPOINTS.values(),REPORT,TIMING)),"refuse overwrite")
    output.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    cfg,prepared,tok,profile,config_sha=bound_plan(root)
    baseline_path=Path(baseline_path) if baseline_path else root/"artifacts/ch39"/BASELINE
    baseline_sha=check_baseline(baseline_path,config_sha,cfg)
    tok_path=root/BASE_REL/"tokenizer.json"
    model,_,base=load_ch39_base(root)
    prep_seconds=perf_counter()-start
    sft,sft_binding,sft_seconds=train_stage("sft",model,cfg,config_sha,prepared["sft"],profile,output,BASE_CKPT_SHA)
    # two independent loads from the same SFT point; an independent DPO optimizer.
    policy=load_sft_checkpoint(output/"sft.ckpt",sft_binding,tokenizer_path=tok_path)
    reference=load_sft_checkpoint(output/"sft.ckpt",sft_binding,tokenizer_path=tok_path)
    require(model_digest(reference)==model_digest(policy)==sft["checkpoint"]["model_sha256"],"SFT reload digest")
    ref_metrics={s:asdict(evaluate_sft(policy,bs)) for s,bs in prepared["sft"]["fixed"].items()}
    require(all(ref_metrics[s]==sft["observations"][-1][s] for s in ("train","val")),"SFT reload metrics differ")
    sft["reload_metrics_exact"]=True
    reference.requires_grad_(False); reference.eval()
    del model
    dpo,dpo_binding,dpo_seconds=train_stage("dpo",policy,cfg,config_sha,prepared["dpo"],profile,output,
                                             sft["checkpoint"]["sha256"],reference)
    reopened=load_dpo_checkpoint(output/"dpo.ckpt",dpo_binding,tokenizer_path=tok_path)
    require(model_digest(reopened)==dpo["checkpoint"]["model_sha256"],"DPO reload digest")
    dpo_metrics={s:asdict(evaluate_dpo(reopened,reference,bs,beta=HYPER["dpo"]["beta"]))
                 for s,bs in prepared["dpo"]["fixed"].items()}
    require(all(dpo_metrics[s]==dpo["observations"][-1][s] for s in ("train","val")),"DPO reload metrics differ")
    require(model_digest(reference)==sft["checkpoint"]["model_sha256"],"reference mutated")
    dpo["reload_metrics_exact"]=True
    sft_regression={s:asdict(evaluate_sft(reopened,bs)) for s,bs in prepared["sft"]["fixed"].items()}
    report={"chapter":39,"status":"PASS","config_sha256":config_sha,"training_config_sha256":config_sha,
            "base":base,"baseline_evidence_sha256":baseline_sha,"baseline_gate":"identity/hash only; no scores used",
            "geometry":cfg["geometry"],"tokenizer_sha256":TOKENIZER_SHA,"parameters":base["parameters"],
            "sft":sft,"dpo":dpo,"post_dpo_sft_metrics":sft_regression,"selection":"fixed_terminal_only",
            "reserved_eval_tokens_encoded_in_training":0,"reserved_eval_model_forwards_in_training":0,
            "test_scoring_in_training":0,"ch39_tokenizer_fit_calls":0,"unrelated_historical_weights_loaded":0,
            "ch38_base_loaded":True,"ch38_bpe_rebuild_verification":True,
            "status_scope":"engineering execution only; heldout evaluation in separate script",
            "limits":["tiny authored educational data", "weights-only, not resumable SFT/DPO",
                      "CPU FP32 only","terminal weights not chosen by validation or heldout metrics"]}
    write_json(output/REPORT,report)
    import resource
    write_json(output/TIMING,{"prepare_seconds":prep_seconds,"sft_seconds":sft_seconds,"dpo_seconds":dpo_seconds,
                              "seconds_total":perf_counter()-start,"peak_process_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              "threads":torch.get_num_threads(),"torch":str(torch.__version__),"scope":"local timing; excluded from deterministic comparison"})
    return report
