"""CH26 — independent stdlib report, data, lineage and raw tensor audit.

No project training/evaluation imports, test BPE, model forward or generation rerun.
Checks reported metrics and artifacts; does not certify model capabilities.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import struct
import unicodedata
import zipfile
from audit_ch22 import ROOT, canonical, close, load, meta, parse, require, sha, verify_meta
from audit_ch23 import expected_shapes, independent_bpe
from audit_ch24 import read_jsonl, normalize, make_frames, validate_data, audit_template
from audit_ch25 import eq, lr_at, raw_sft_checkpoint, read_csv, audit_generation_result

CONFIG = ROOT/"configs/training/ch26.json"
CONFIG_SHA = "1a47785d10f19dfe34bfac66984e5c90d70fb61a3bef50b11754cfaa2f777216"
DATA_SHA = "a10f871a97a48b994b9b8aa26283d6d273427646b390940cd0e0873053f268cc"
SPLITS = ("train","val","test")
COUNTS = {"train":24,"val":8,"test":8}
FIELDS = {"id","group_id","language","prompt","chosen","rejected","provenance","license"}
EOS = 258

def text(s):
    require(type(s) is str and s.strip() and s == s.strip()
            and not any(unicodedata.category(c) in ("Cc","Cs") for c in s),"valid field text")
    s.encode("utf-8", errors="strict")

def audit_sources(cfg):
    eq(sha(CONFIG.read_bytes()),CONFIG_SHA,"predeclared config")
    eq(cfg["chapter"],26,"chapter")
    eq(cfg["format"],"arabic_llm.ch26_dpo","config format")
    eq(cfg["version"],1,"config version")
    eq(cfg["epochs"],16,"epoch budget")
    eq(cfg["beta"],0.2,"beta")
    eq(cfg["batching"],{"accumulation_steps":2,"batch_size":4,"context_length":128},"batching")
    eq(cfg["budget"],{"micro_batches_per_epoch":6,"test_pairs":8,"total_attempted_windows":48,
                      "total_train_pairs":384,"train_pairs":24,"val_pairs":8,"windows_per_epoch":3},"budget")
    eq(cfg["selection"],{"direction":"min","early_stopping":False,"eligible_epochs":"1..16",
                         "metric":"val_mean_loss","ties":"earliest"},"selection")
    eq(cfg["optimizer"]["fresh_state"],True,"fresh optimizer")
    eq(cfg["backend"],"sdpa_math","backend");eq(cfg["precision"],"fp32","precision")
    eq(cfg["device"],"cpu","device");eq(cfg["threads"],1,"threads")
    refs=cfg["references"]
    expected={"dataset_manifest":"data/ch26/manifest.json","sft_checkpoint":"artifacts/ch25_sft.ckpt",
              "sft_config":"configs/training/ch25.json","sft_report":"artifacts/ch25_report.json",
              "template":"artifacts/ch24_chat_template.json","tokenizer":"artifacts/tokenizer_ch02.json"}
    eq(set(refs),set(expected),"dependency names")
    for k,path in expected.items():
        eq(refs[k]["path"],path,"reference path "+k)
        eq(refs[k]["sha256"],sha((ROOT/path).read_bytes()),"dependency SHA "+k)
    sft_report=load(ROOT/expected["sft_report"])
    path=ROOT/expected["sft_checkpoint"]
    verify_meta(path,sft_report["checkpoint"])
    source=raw_sft_checkpoint(path,sft_report["checkpoint"]["binding"])
    eq(source["model_sha256"],sft_report["checkpoint"]["model_sha256"],"prior weight digest")
    model=sft_report["checkpoint"]["binding"]["model_config"]
    eq(model,load(ROOT/"configs/model/tiny_frozen.json"),"model geometry")
    eq(model["tokenizer_sha256"],refs["tokenizer"]["sha256"],"tokenizer digest")
    return source,model,sft_report

def audit_data(cfg):
    data=ROOT/"data/ch26"
    eq(cfg["references"]["dataset_manifest"]["sha256"],DATA_SHA,"data binding")
    eq(sha((data/"manifest.json").read_bytes()),DATA_SHA,"manifest SHA")
    manifest=load(data/"manifest.json")
    eq(set(manifest),{"format","version","validation","files"},"manifest keys")
    eq(manifest["format"],"arabic_llm.preference_data","manifest format")
    eq(manifest["version"],1,"manifest version")
    eq(set(manifest["files"]),set(SPLITS),"file inventory")
    prior_cfg=load(ROOT/"configs/data/ch24.json")
    prior_report=load(ROOT/"artifacts/ch24_report.json")
    prior,_=validate_data(prior_cfg,prior_report)
    prior_ids={r["id"] for rows in prior.values() for r in rows}
    prior_groups={r["group_id"] for rows in prior.values() for r in rows}
    prior_user={normalize(m["content"]) for rows in prior.values() for r in rows for m in r["messages"] if m["role"]=="user"}
    ids=set(); owner={}; members={}; users=set(); pairs=set()
    records={}; fps={}; counts={}
    for split in SPLITS:
        path=data/(split+".jsonl")
        record_meta=manifest["files"][split]
        eq(set(record_meta),{"sha256","fingerprint"},"split meta keys")
        eq(record_meta["sha256"],sha(path.read_bytes()),"split raw SHA")
        rows=read_jsonl(path)
        eq(len(rows),COUNTS[split],"split count")
        fps[split]=sha(canonical(rows))
        eq(fps[split],record_meta["fingerprint"],"split fingerprint")
        records[split]=rows
        languages=Counter(); groups=set()
        for r in rows:
            eq(set(r),FIELDS,"record fields")
            for f in FIELDS-{"prompt"}: text(r[f])
            require(r["language"] in {"ar","en"},"language")
            require(r["id"] not in ids|prior_ids,"record ID")
            ids.add(r["id"]);require(r["group_id"] not in prior_groups,"CH24 group")
            eq(owner.setdefault(r["group_id"],split),split,"group overlap")
            members.setdefault(r["group_id"],[]).append(r["language"])
            groups.add(r["group_id"]);languages[r["language"]]+=1
            p=r["prompt"]
            require(type(p) is list and tuple(m["role"] for m in p) in (("user",),("system","user")),"single-turn prompt")
            for m in p:
                eq(set(m),{"role","content"},"message fields");text(m["content"])
            user=normalize(p[-1]["content"])
            require(user not in users|prior_user,"normalized user overlap")
            users.add(user)
            outputs=sorted((normalize(r["chosen"]),normalize(r["rejected"])))
            require(outputs[0]!=outputs[1],"distinct normalized responses")
            key=sha(canonical([[(m["role"],normalize(m["content"])) for m in p],outputs]))
            require(key not in pairs,"pair overlap");pairs.add(key)
        eq(languages, {"ar":len(rows)//2,"en":len(rows)//2},"split bilingual balance")
        counts[split]={"records":len(rows),"groups":len(groups),"languages":dict(languages)}
    for group,langs in members.items(): eq(sorted(langs),["ar","en"],"group "+group)
    summary={"records":len(ids),"groups":len(owner),"splits":counts,
             "group_assignments":dict(sorted(owner.items())),
             "unique_normalized_user_prompts":len(users),"unique_normalized_pairs":len(pairs),
             "cross_split_group_overlap":0,"normalized_user_prompt_overlap":0,"normalized_pair_overlap":0,
             "ch24_exact_user_prompt_overlap":0,"ch24_dataset_fingerprint":prior_report["dataset_fingerprint"],
             "semantic_independence_proven":False}
    eq(manifest["validation"],summary,"data validation summary")
    fingerprint=sha(canonical({"manifest":DATA_SHA,"splits":fps}))
    # BPE is invoked only after deleting held-out text from the encode source.
    train_val={s:records[s] for s in ("train","val")}; del records
    encode=independent_bpe()
    audit_template(ROOT/"artifacts",prior_report,prior_cfg,encode)
    rebuilt={}; lengths={}; valid={}; shapes={}
    for s,rows in train_val.items():
        rebuilt[s]=[];lengths[s]=[];valid[s]={"chosen":0,"rejected":0}
        for r in rows:
            prefix,*_=make_frames(r["prompt"],encode,True)
            result={"id":r["id"],"prompt_ids":prefix,"record":r}
            row={"id":r["id"]}
            for branch in ("chosen","rejected"):
                ids,spans,roles,kinds=make_frames(r["prompt"]+[{"role":"assistant","content":r[branch]}],encode)
                eq(ids[:len(prefix)],prefix,"exact token prefix")
                mask=[a=="assistant" and k in ("content","eos") for a,k in zip(roles[1:],kinds[1:])]
                positions=[i for i,m in enumerate(mask) if m]
                eq(positions,list(range(len(prefix)-1,len(ids)-1)),"shifted completion mask")
                require(len(positions)>=2 and ids[-1]==EOS,"content plus EOS")
                row[branch]=len(positions);valid[s][branch]+=len(ids)-1
                result[branch]={"ids":ids,"target_mask":mask,"length":len(ids)-1,
                                "answer_tokens":len(positions)}
            lengths[s].append(row);rebuilt[s].append(result)
        shapes[s]={b:[len(rows),max(r[b]["length"] for r in rebuilt[s])] for b in ("chosen","rejected")}
    targets={s:length_summary(v) for s,v in lengths.items()}
    return fingerprint,fps,summary,rebuilt,lengths,targets,valid,shapes

def length_summary(rows):
    c,r=[x["chosen"] for x in rows],[x["rejected"] for x in rows]
    return {"pair_count":len(rows),"chosen_targets":sum(c),"rejected_targets":sum(r),
            "chosen_min":min(c),"chosen_max":max(c),"chosen_mean":sum(c)/len(c),
            "rejected_min":min(r),"rejected_max":max(r),"rejected_mean":sum(r)/len(r),
            "chosen_longer_pairs":sum(a>b for a,b in zip(c,r)),
            "rejected_longer_pairs":sum(a<b for a,b in zip(c,r)),
            "equal_length_pairs":sum(a==b for a,b in zip(c,r))}

def plan_from_rows(cfg,rebuilt):
    plan=[]; size=cfg["batching"]["batch_size"]; accum=cfg["batching"]["accumulation_steps"]
    rows=rebuilt["train"]
    for epoch in range(1,17):
        order=list(rows);random.Random(cfg["data_order_seed"]+epoch).shuffle(order)
        micros=[order[i:i+size] for i in range(0,len(order),size)]
        windows=[]
        for i in range(0,len(micros),accum):
            mb=micros[i:i+accum]
            windows.append({"window":len(windows)+1,"microbatch_record_ids":[[r["id"] for r in m] for m in mb],
                           "microbatch_pair_counts":[len(m) for m in mb],
                           "microbatch_chosen_targets":[sum(r["chosen"]["answer_tokens"] for r in m) for m in mb],
                           "microbatch_rejected_targets":[sum(r["rejected"]["answer_tokens"] for r in m) for m in mb],
                           "pair_count":sum(len(m) for m in mb)})
        eq(len(windows),3,"windows per epoch")
        eq(sum(w["pair_count"] for w in windows),24,"pairs per epoch")
        plan.append({"epoch":epoch,"shuffle_seed":cfg["data_order_seed"]+epoch,"windows":windows})
    return plan

def near_fp32(x,y,name,tol=5e-6):
    # Per-pair FP32 log-prob subtraction + mean by FP64 may not equal
    # subtraction of means bit-for-bit; absolute tolerance covers rounding.
    require(type(x) in (float,int) and math.isfinite(x) and abs(x-y)<=tol,name)

def check_metric(m,split,cfg,baseline):
    n=COUNTS[split]
    eq(m["pair_count"],n,"metric pairs")
    eq(m["batches"],n//cfg["batching"]["batch_size"],"fixed eval batches")
    for k,v in m.items(): require(type(v) in (int,float) and math.isfinite(v),"finite metric "+k)
    require(m["sum_loss"]>=0,"nonnegative loss")
    close(m["mean_loss"],m["sum_loss"]/n,"pair-weighted loss")
    wins,ties=m["chosen_win_count"],m["tie_count"]
    require(type(wins) is int and type(ties) is int and 0<=wins<=n and 0<=ties<=n-wins,"reward ranks")
    close(m["accuracy"],(wins+0.5*ties)/n,"half ties accuracy")
    for branch in ("policy","reference"):
        c,r=[m[f"mean_{branch}_{name}_logp"] for name in ("chosen","rejected")]
        require(c<=0 and r<=0,"log-probs nonpositive")
        near_fp32(m[f"mean_{branch}_gap"],c-r,"gap from mean log-prob")
    near_fp32(m["mean_margin"],cfg["beta"]*(m["mean_policy_gap"]-m["mean_reference_gap"]),"beta-scaled reward margin")
    z=-m["mean_margin"]
    jensen=max(0,z)+math.log1p(math.exp(-abs(z)))
    require(m["mean_loss"]+5e-6>=jensen,"convex softplus lower bound")
    if baseline is None:
        near_fp32(m["mean_loss"],math.log(2),"identical models ln2",1e-6)
        eq(m["mean_margin"],0.0,"identical models margin")
        eq(m["accuracy"],0.5,"identical models tie accuracy")
        eq(ties,n,"all initial margins tied");eq(wins,0,"no initial strict winners")
        for branch in ("chosen","rejected"):
            eq(m[f"mean_policy_{branch}_logp"],m[f"mean_reference_{branch}_logp"],"identical initial logps")
    else:
        for name in ("mean_reference_gap","mean_reference_chosen_logp","mean_reference_rejected_logp"):
            eq(m[name],baseline[name],"fixed-order reference invariance")

def audit_training(artifacts,cfg,report,rebuilt):
    plan=plan_from_rows(cfg,rebuilt)
    eq(report["run"]["data_plan"],plan,"independent deterministic plan")
    eq(report["frozen_data"]["plan_sha256"],sha(canonical(plan)),"plan SHA")
    history=read_csv(artifacts/"ch26_history.csv")
    eq(len(history),48,"window rows")
    obs=report["run"]["observations"]
    eq([o["epoch"] for o in obs],list(range(17)),"17 observations")
    attempted=succeeded=consumed=updated=0
    exposures=Counter();success_losses=[]
    for ep,o in enumerate(obs):
        if ep:
            for spec in plan[ep-1]["windows"]:
                w=history[attempted];attempted+=1
                eq(int(w["epoch"]),ep,"history epoch");eq(int(w["window"]),spec["window"],"history window")
                for k in ("microbatch_record_ids","microbatch_pair_counts","microbatch_chosen_targets","microbatch_rejected_targets"):
                    eq(parse(w[k]),spec[k],k)
                for b in spec["microbatch_record_ids"]: exposures.update(b)
                count=spec["pair_count"];consumed+=count
                eq(int(w["pair_count"]),count,"history pair count")
                eq(int(w["micro_batches"]),len(spec["microbatch_pair_counts"]),"micro count")
                eq(int(w["attempt"]),attempted,"attempt clock")
                eq(int(w["attempted_windows_after"]),attempted,"after attempt")
                close(float(w["lr"]),lr_at(cfg,succeeded+1),"LR clock")
                require(w["skipped"] in ("True","False"),"skip flag")
                if w["skipped"]=="False":
                    succeeded+=1;updated+=count
                    eq(int(w["update"]),succeeded,"update clock")
                    eq(int(w["processed_micro_batches"]),int(w["micro_batches"]),"processed micro batches")
                    total=float(w["sum_loss"]);require(total>=0,"window nonnegative loss")
                    close(float(w["mean_loss"]),total/count,"pair window mean loss")
                    success_losses.append(total)
                    norm,clipped=float(w["grad_norm"]),float(w["clipped_grad_norm"])
                    require(math.isfinite(norm) and math.isfinite(clipped) and norm>=0
                            and 0<=clipped<=min(norm,cfg["max_grad_norm"])+1e-6,"clip bound")
                    eq(w["skip_reason"],"","successful reason")
                else:
                    eq(w["update"],"","skip no update");require(bool(w["skip_reason"]),"skip reason")
                    processed=int(w["processed_micro_batches"]);require(0<=processed<=int(w["micro_batches"]),"skip processed")
                    if processed<int(w["micro_batches"]):
                        eq(w["sum_loss"],"","partial loss absent");eq(w["mean_loss"],"","partial mean absent")
                    elif w["sum_loss"]!="":
                        close(float(w["mean_loss"]),float(w["sum_loss"])/count,"skipped window pair mean")
                eq(int(w["successful_updates_after"]),succeeded,"after success")
        for k,v in (("attempted_windows",attempted),("successful_updates",succeeded),
                    ("skipped_windows",attempted-succeeded),("consumed_pairs",consumed),("updated_pairs",updated)):
            eq(o[k],v,"observation "+k)
        for s in ("train","val"): check_metric(o[s],s,cfg,obs[0][s] if ep else None)
    eq(dict(exposures),{r["id"]:16 for r in rebuilt["train"]},"each train record 16 exposures")
    eq(consumed,384,"total pair exposures")
    epoch_rows=[{**{k:v for k,v in o.items() if k not in ("train","val")},
                 **{f"{s}_{k}":v for s in ("train","val") for k,v in o[s].items()}} for o in obs]
    eq(read_csv(artifacts/"ch26_epochs.csv"),
       [{k:"" if v is None else str(v) for k,v in r.items()} for r in epoch_rows],"epoch CSV vs JSON")
    best=min(obs[1:],key=lambda o:(o["val"]["mean_loss"],o["epoch"]))
    trace=report["run"]["selection_trace"]
    eq(len(trace),16,"candidate trace")
    previous=math.inf
    for c,o in zip(trace,obs[1:]):
        eq(c["epoch"],o["epoch"],"candidate epoch")
        eq(c["val_loss"],o["val"]["mean_loss"],"candidate metric")
        eq(c["selected_at_epoch"],c["val_loss"]<previous,"earliest strict improvement")
        previous=min(previous,c["val_loss"])
        for k in ("attempted_windows","successful_updates"): eq(c[k],o[k],"candidate clock")
        for k in ("candidate_sha256","model_sha256"):
            require(type(c[k]) is str and len(c[k])==64 and all(x in "0123456789abcdef" for x in c[k]),"candidate SHA")
        require(type(c["candidate_bytes"]) is int and c["candidate_bytes"]>0,"candidate size")
    selected=trace[best["epoch"]-1]
    summary={"attempted_windows":attempted,"successful_updates":succeeded,"skipped_windows":attempted-succeeded,
             "consumed_pairs":consumed,"updated_pairs":updated,"skipped_pair_exposures":consumed-updated,
             "successful_window_sum_loss":math.fsum(success_losses),
             "successful_window_mean_loss":math.fsum(success_losses)/updated if updated else None,
             "baseline":obs[0],"selected":best,"final":obs[-1]}
    for k in ("attempted_windows","successful_updates","skipped_windows","consumed_pairs","updated_pairs"):
        eq(report["run"][k],summary[k],"terminal "+k)
    eq(report["run"]["terminal_model_sha256"],trace[-1]["model_sha256"],"terminal digest")
    eq(report["run"]["planned_windows"],48,"planned windows")
    eq(report["run"]["optimizer_final_state_count"],20 if succeeded else 0,"optimizer state count")
    eq(report["run"]["selected_reload_metrics_exact"],True,"recorded reload metrics")
    return best,selected,summary


def raw_dpo_checkpoint(path, expected_binding):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        eq(len(set(names)), len(names), "unique ZIP member names")
        eq(archive.testzip(), None, "ZIP CRC")
        require(all(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1
                    for info in archive.infolist()), "plain unencrypted raw ZIP")
        manifest = parse(archive.read("manifest.json"))
        eq(manifest["format"], "arabic_llm.training_checkpoint", "container format")
        eq(manifest["version"], 1, "container version")
        eq(manifest["byte_order"], "little", "container byte order")
        md_raw = archive.read("metadata.json")
        metadata = parse(md_raw)
        eq(manifest["metadata"]["nbytes"], len(md_raw), "metadata bytes")
        eq(manifest["metadata"]["sha256"], sha(md_raw), "metadata digest")
        eq(set(metadata), {"format", "version", "kind", "resumable", "binding",
                           "architecture", "model_sha256"}, "weights-only metadata fields")
        eq(metadata["format"], "arabic_llm.dpo_weights", "DPO metadata format")
        eq(metadata["version"], 1, "metadata version")
        eq(metadata["kind"], "weights_only", "no resume claim")
        eq(metadata["resumable"], False, "no optimizer/RNG restore")
        eq(metadata["architecture"], {"base": 10000.0, "eps": 1e-5,
                                      "backend": "sdpa_math", "dtype": "float32"},
           "architecture contract")
        eq(metadata["binding"], expected_binding, "independent expected binding")
        shapes = expected_shapes(expected_binding["model_config"])
        expected_members = {"manifest.json", "metadata.json"}
        weights = {}
        for i, desc in enumerate(manifest["tensors"]):
            name, member = desc["name"], desc["member"]
            require(name.startswith("model/"), "no optimizer/RNG tensors")
            key = name[6:]
            require(key in shapes and key not in weights, "exact unique model weight names")
            eq(member, f"tensor-{i:06d}.bin", "canonical payload member")
            expected_members.add(member)
            eq(desc["dtype"], "float32", "tensor dtype")
            eq(desc["shape"], shapes[key], "tensor shape")
            raw = archive.read(member)
            n = math.prod(shapes[key])
            eq(len(raw), n * 4, "payload length from shape")
            eq(desc["nbytes"], len(raw), "declared payload length")
            eq(desc["sha256"], sha(raw), "tensor raw SHA")
            require(all(math.isfinite(v) for (v,) in struct.iter_unpack("<f", raw)),
                    "finite raw floats")
            weights[key] = {"shape": shapes[key], "dtype": "torch.float32", "sha256": sha(raw)}
        eq(set(weights), set(shapes), "all expected model weights")
        eq(list(weights), sorted(weights), "canonical tensor names")
        eq(set(names), expected_members, "no extraneous archive members")
        eq(len(weights), 20, "weight tensor count")
        count = sum(math.prod(s) for s in shapes.values())
        eq(count, 147776, "model parameter count")
        digest = sha(canonical(weights))
        eq(metadata["model_sha256"], digest, "raw model digest")
    return {**meta(path), "metadata_sha256": sha(md_raw), "model_sha256": digest,
            "zip_members": len(names), "weight_tensors": len(weights),
            "model_parameters": count, "tensor_payload_bytes": count * 4,
            "resumable": False, "binding": metadata["binding"]}


def audit_generations(path,cfg,base_sha,chosen,rows):
    report=load(path)
    eq(report["chapter"],26,"generation chapter")
    eq(report["config"],cfg["generation"],"generation config")
    eq(cfg["generation"]["record_ids"],["ch26-13-ar","ch26-13-en"],"fixed val generation IDs")
    eq(report["base_model_sha256"],base_sha,"baseline generation lineage")
    eq(report["selected_model_sha256"],chosen["model_sha256"],"selected generation lineage")
    eq(report["selected_epoch"],chosen["epoch"],"generation epoch")
    by_id={x["id"]:x for x in rows}
    out={}
    for phase in ("before","selected"):
        eq([r["id"] for r in report[phase]],cfg["generation"]["record_ids"],"fixed generation order")
        out[phase]=[]
        for r in report[phase]:
            source=by_id[r["id"]]
            raw=source["record"]
            eq(r["split"],"val","generation split")
            for k,v in (("language",raw["language"]),("chosen",raw["chosen"]),("rejected",raw["rejected"]),("messages",raw["prompt"])):
                eq(r[k],v,"generation "+k)
            for method in ("greedy","sampling"):
                x=r[method]
                audit_generation_result(x,source["prompt_ids"],cfg["generation"]["max_new_tokens"])
                out[phase].append({"id":r["id"],"method":method,"generated_tokens":len(x["generated_ids"]),
                                   "reason":x["stop_reason"],"utf8_valid":x["utf8_valid"]})
    return out

def audit(artifacts):
    cfg=load(CONFIG)
    base,model,sft=audit_sources(cfg)
    fingerprint,fps,data,rebuilt,lengths,targets,valid,shapes=audit_data(cfg)
    eq({s:[t["chosen_targets"],t["rejected_targets"]] for s,t in targets.items()},
       {"train":[114,112],"val":[48,46]},"frozen branch supervised token budgets")
    eq(valid,{"train":{"chosen":859,"rejected":857},"val":{"chosen":311,"rejected":309}},"valid targets")
    report_path=artifacts/"ch26_report.json"
    report=load(report_path)
    eq(report["chapter"],26,"report chapter")
    eq(report["status"],"PASS","report status")
    eq(report["config"],cfg,"report config")
    eq(report["config_sha256"],CONFIG_SHA,"report config SHA")
    eq(report["model"],model,"report model geometry")
    eq(report["parameters"],147776,"parameters")
    base_sha=base["model_sha256"]
    eq(report["initial_model_sha256"],base_sha,"initial policy")
    eq(report["base"]["selected_epoch"],sft["checkpoint"]["selected_epoch"],"SFT selected epoch")
    eq(report["base"]["model_sha256"],base_sha,"SFT base digest")
    eq(report["base"]["checkpoint_sha256"],cfg["references"]["sft_checkpoint"]["sha256"],"SFT file digest")
    eq(report["base"]["new_optimizer_initial_state_count"],0,"fresh optimizer")
    ref=report["reference"]
    for k in ("initial_model_sha256","terminal_model_sha256","selected_reload_model_sha256"):
        eq(ref[k],base_sha,"reported immutable reference "+k)
    for k in ("all_parameters_frozen","eval_mode","storage_disjoint_checked","optimizer_excluded","verified_unchanged_at_each_epoch"):
        eq(ref[k],True,"recorded reference guard "+k)
    frozen=report["frozen_data"]
    for k,v in (("references",cfg["references"]),("dataset_fingerprint",fingerprint),("split_fingerprints",fps),
                ("records",COUNTS),("assistant_target_lengths",lengths),("assistant_targets_per_pass",targets),
                ("valid_targets_per_pass",valid)):
        eq(frozen[k],v,"frozen "+k)
    for name in ("preference","instruction","pretraining"):
        for suffix in ("test_tokens_encoded","test_model_evaluations"):
            eq(frozen[name+"_"+suffix],0,"reported held-out untouched")
    eq(set(report["outputs"]),{"ch26_history.csv","ch26_epochs.csv","ch26_generations.json"},"report output inventory")
    for name,d in report["outputs"].items(): verify_meta(artifacts/name,d)
    best,selected,training=audit_training(artifacts,cfg,report,rebuilt)
    for b in ("chosen","rejected"):
        eq(report["run"][f"consumed_{b}_targets"],16*targets["train"][f"{b}_targets"],"consumed branch token exposures")
    refs=cfg["references"]
    binding={"model_config":model,"tokenizer_sha256":refs["tokenizer"]["sha256"],
             "template_sha256":refs["template"]["sha256"],"dataset_manifest_sha256":DATA_SHA,
             "dataset_fingerprint":fingerprint,"sft_checkpoint_sha256":refs["sft_checkpoint"]["sha256"],
             "reference_model_sha256":base_sha,"dpo_config_sha256":CONFIG_SHA,"beta":cfg["beta"],
             "selected_epoch":best["epoch"],"selected_updates":best["successful_updates"],
             "selected_val_loss":best["val"]["mean_loss"]}
    ckpt=report["checkpoint"]
    for k,v in (("selected_epoch",best["epoch"]),("successful_updates",best["successful_updates"]),
                ("attempted_windows",best["attempted_windows"]),("val_loss",best["val"]["mean_loss"]),
                ("model_sha256",selected["model_sha256"]),("sha256",selected["candidate_sha256"]),
                ("bytes",selected["candidate_bytes"]),("binding",binding),("weights_only",True),
                ("resumable_training",False)): eq(ckpt[k],v,"checkpoint "+k)
    p=artifacts/"ch26_dpo.ckpt"
    verify_meta(p,ckpt)
    raw=raw_dpo_checkpoint(p,binding)
    eq(raw["model_sha256"],selected["model_sha256"],"raw selected policy digest")
    generations=audit_generations(artifacts/"ch26_generations.json",cfg,base_sha,selected,rebuilt["val"])
    return {"chapter":26,"status":"PASS","scope":"stdlib audit of data, arithmetic, recorded lineage and raw policy/generation artifacts; no training or inference rerun; no test tokenization",
            "report":meta(report_path),"config_sha256":CONFIG_SHA,"dataset_fingerprint":fingerprint,
            "data":data,"answer_lengths":lengths,"valid_targets_per_pass":valid,"full_split_shapes":shapes,
            "assistant_targets_per_pass":targets,"base_raw":base,"training":training,"selected_checkpoint_raw":raw,
            "generations":generations,"test_tokens_encoded_by_audit":0,"model_forwards_by_audit":0,
            "metric_absolute_tolerance_fp32":5e-6}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.artifacts)
    p=args.output or args.artifacts/"ch26_independent_audit.json"
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    t=result["training"]
    print(f"PASS independent CH26 audit: 32 encoded train/val pairs, {t['attempted_windows']} windows, {t['consumed_pairs']} pair exposures, selected epoch {t['selected']['epoch']}, 20 raw policy tensors, 8 generation transcripts; no test tokenization or model forwards")
    print("SHA-256",sha(p.read_bytes()))

if __name__=="__main__":
    main()
