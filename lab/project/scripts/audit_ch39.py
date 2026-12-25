"""Independent standard-library audit for the CH39 weights-only lineage.

Does not import a project tokenizer, model, optimizer or training routine.
Content digests check identity, not authorship or signature authenticity.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import Mapping
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE_CHECKPOINT_SHA = "32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02"
BASE_MODEL_SHA = "02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d"
TOKENIZER_SHA = "fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(data: bytes):
    return sha256(data).hexdigest()

def file_sha(path: Path):
    return digest(path.read_bytes())

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",",":"), allow_nan=False).encode("utf-8")

def expected_shapes(c: Mapping) -> dict:
    d,v,l,f=c["d_model"],c["vocab_size"],c["n_layers"],c["ffn_hidden_dim"]
    kv=c["n_kv_heads"]*c["head_dim"]
    require(c["tie_embeddings"] is True and c["linear_bias"] is False, "architecture")
    require(d==c["n_q_heads"]*c["head_dim"], "head geometry")
    shapes={"token_embedding.weight":[v,d],"final_norm.weight":[d]}
    suffixes={"attention.out_weight":[d,d],"attention.qkv.q_weight":[d,d],
              "attention.qkv.k_weight":[kv,d],"attention.qkv.v_weight":[kv,d],
              "ffn.down_weight":[d,f],"ffn.gate_weight":[f,d],"ffn.up_weight":[f,d],
              "norm1.weight":[d],"norm2.weight":[d]}
    for i in range(l):
        shapes.update({f"blocks.{i}.{n}":s for n,s in suffixes.items()})
    return shapes

def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    require(math.isfinite(beta) and beta>0, "beta")
    z=beta*((policy_chosen-policy_rejected)-(ref_chosen-ref_rejected))
    require(math.isfinite(z), "nonfinite margin")
    return max(0.,-z)+math.log1p(math.exp(-abs(z)))

def read_weights_checkpoint(path: Path, model_config: dict, stage: str) -> dict:
    require(stage in ("sft","dpo"),"stage")
    expected=expected_shapes(model_config)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and z.testzip() is None,"ZIP member integrity")
        mf=json.loads(z.read("manifest.json"))
        require(mf["byte_order"]=="little","byte order")
        meta_raw=z.read("metadata.json")
        require(len(meta_raw)==mf["metadata"]["nbytes"] and digest(meta_raw)==mf["metadata"]["sha256"],"metadata digest")
        meta=json.loads(meta_raw)
        require(meta["format"]==f"arabic_llm.{stage}_weights" and meta["version"]==1 and
                meta["kind"]=="weights_only" and meta["resumable"] is False,"weights-only contract")
        require(meta["binding"]["model_config"]==model_config and
                meta["binding"]["tokenizer_sha256"]==model_config["tokenizer_sha256"],"config/tokenizer identity")
        require(meta["architecture"]=={"backend":"sdpa_math","base":10000.0,
                                        "eps":1e-5,"dtype":"float32"},"execution contract")
        got={}; members={"manifest.json","metadata.json"}; count=0
        for entry in mf["tensors"]:
            name=entry["name"]
            require(name.startswith("model/"),"unexpected optimizer/RNG member")
            name=name[len("model/"):]
            require(name in expected and name not in got and entry["member"] not in members,"tensor name/member")
            shape=entry["shape"]
            require(shape==expected[name] and entry["dtype"]=="float32","tensor geometry")
            raw=z.read(entry["member"]); n=math.prod(shape)
            require(len(raw)==entry["nbytes"]==n*4 and digest(raw)==entry["sha256"],"tensor bytes")
            floats=array("f"); floats.frombytes(raw)
            if sys.byteorder!="little": floats.byteswap()
            require(len(floats)==n and all(math.isfinite(x) for x in floats),"nonfinite tensor")
            got[name]={"shape":shape,"dtype":"torch.float32","sha256":digest(raw)}
            members.add(entry["member"]); count+=n
        require(set(got)==set(expected) and members==set(names),"exact tensor coverage")
        computed=digest(canonical(got))
        require(computed==meta["model_sha256"],"independent model digest")
    return {"stage":stage,"checkpoint_sha256":file_sha(path),"checkpoint_bytes":path.stat().st_size,
            "model_sha256":computed,"parameters":count,"tensor_members":len(got),
            "all_finite":True,"resumable":False,"binding":meta["binding"]}

def load(path):
    return json.loads(Path(path).read_bytes())

def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines()]

def norm(s):
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())

def audit_data(root):
    from collections import Counter
    source=root/"data/ch39"
    cfg=load(root/"configs/capstone/ch39_data.json")
    manifest=load(source/"manifest.json")
    require(file_sha(source/"manifest.json")==cfg["manifest_sha256"], "manifest identity")
    for name,h in manifest["sha256"].items():
        require(file_sha(source/name)==h,"data file digest "+name)
    sft={s:jsonl(source/f"sft_{s}.jsonl") for s in ("train","val")}
    pref={s:jsonl(source/f"preferences_{s}.jsonl") for s in ("train","val")}
    tasks=jsonl(source/"eval.jsonl")
    sets={s:{r["group_id"] for r in sft[s]} for s in sft}
    sets["test"]={r["group_id"] for r in tasks}
    require([len(sets[s]) for s in ("train","val","test")]==[30,6,12],
            "group counts")
    require(len(set.union(*sets.values()))==48,"group leakage")
    prompt_keys=[]; all_ids=[]
    for split,rows in {**sft,"test":tasks}.items():
        require(Counter(r["language"] for r in rows)=={"ar":len(rows)//2,"en":len(rows)//2},
                "language balance")
        for g in sets[split]:
            require(Counter(r["language"] for r in rows if r["group_id"]==g)=={"ar":1,"en":1},
                    "bilingual group")
        for row in rows:
            msgs=row["messages"] if split!="test" else row["prompt"]
            users=[m["content"] for m in msgs if m["role"]=="user"]
            require(len(users)==1,"single user")
            prompt_keys.append(norm(users[0])); all_ids.append(row["id"])
    require(len(prompt_keys)==len(set(prompt_keys))==96 and len(set(all_ids))==96,
            "exact lexical prompt/id overlap")
    previous={norm(r["text"]) for r in jsonl(root/"data/ch38/corpus.jsonl")}
    require(not previous.intersection(prompt_keys),"whole-document overlap CH38")
    for split,rows in pref.items():
        require(len(rows)==(40 if split=="train" else 8),"preference counts")
        require(len({r["id"] for r in rows})==len(rows),"preference ids")
        sft_by_prompt={canonical(r["messages"][:-1]):r for r in sft[split]}
        keys=[]
        for r in rows:
            k=canonical(r["prompt"]); keys.append(k)
            require(k in sft_by_prompt,"preference prompt same-split only")
            s=sft_by_prompt[k]
            require(r["group_id"]==s["group_id"] and r["language"]==s["language"] and
                    r["chosen"]==s["messages"][-1]["content"] and norm(r["chosen"])!=norm(r["rejected"]),
                    "preference chosen binding")
        require(len(set(keys))==len(rows),"duplicate preference prompts")
    require(Counter(r["kind"] for r in tasks)=={"arithmetic":6,"format":6,"context":6,"tool":6},
            "fixed type denominator")
    return {"group_counts":{s:len(g) for s,g in sets.items()},"unique_user_prompts":len(prompt_keys),
            "sft_counts":{s:len(rows) for s,rows in sft.items()},
            "preference_counts":{s:len(rows) for s,rows in pref.items()},"eval_count":len(tasks),
            "exact_whole_ch38_document_overlap":0,"same_split_preference_binding":True,
            "semantic_independence_proven":False}

def build_byte_vocab(tokenizer):
    vocab={i:bytes([i]) for i in range(256)}
    for i,(a,b) in enumerate(tokenizer["merges"],259):
        require(a in vocab and b in vocab,"BPE rule dependency")
        vocab[i]=vocab[a]+vocab[b]
    require(len(vocab)+3==tokenizer["vocab_size"],"vocab size")
    return vocab

def decode_reference(ids,vocab):
    require(all(type(i) is int and i in vocab for i in ids),"ordinary token ids")
    return b"".join(vocab[i] for i in ids)

def strict_tool_match(expected,text):
    """Positive exact typed match for CH39 add/mul references; no tool execution."""
    def pairs(items):
        result={}
        for k,v in items:
            if k in result: raise ValueError("duplicate key")
            result[k]=v
        return result
    try:
        ref=json.loads(expected,object_pairs_hook=pairs)
        obs=json.loads(text,object_pairs_hook=pairs)
        if type(obs) is not dict or set(obs)!={"v","type","tool","args"}:
            return False
        if type(obs["v"]) is not int or obs["v"]!=1 or obs["type"]!="call":
            return False
        if obs["tool"] not in ("add","mul") or type(obs["args"]) is not dict:
            return False
        if set(obs["args"])!={"a","b"} or any(type(v) is not int for v in obs["args"].values()):
            return False
        return obs==ref
    except (ValueError,TypeError,KeyError,RecursionError):
        return False

def audit_evaluation(root,bundle,stage,model_sha,checkpoint_sha):
    tasks={r["id"]:r for r in jsonl(root/"data/ch39/eval.jsonl")}
    filename="baseline_evaluation.json" if stage=="base" else f"{stage}_evaluation.json"
    report=load(bundle/filename)
    require(report["stage"]==stage and report["status"]=="PASS" and
            report["model_sha256"]==model_sha and report["checkpoint_sha256"]==checkpoint_sha,
            "evaluation lineage")
    for field,path in (("data_manifest_sha256","data/ch39/manifest.json"),
                       ("eval_data_sha256","data/ch39/eval.jsonl"),
                       ("evaluation_plan_sha256","configs/capstone/ch39_evaluation.json"),
                       ("training_config_sha256","configs/capstone/ch39_training.json"),
                       ("tokenizer_sha256","artifacts/ch38/tokenizer.json")):
        require(report[field]==file_sha(root/path),"evaluation "+field)
    vocab=build_byte_vocab(load(root/"artifacts/ch38/tokenizer.json"))
    rows=report["evaluation"]["records"]
    require(len(rows)==24 and set(tasks)=={r["id"] for r in rows},"fixed evaluation coverage")
    scores=[]; valid=[]; targets=[]; sums=[]; stops=[]
    for r in rows:
        task=tasks[r["id"]]
        require(r["kind"]==task["kind"] and r["expected"]==task["expected"] and
                r["group_id"]==task["group_id"] and r["language"]==task["language"] and
                r["messages"]==task["prompt"],"frozen references")
        generated=r["generated_ids"]
        require(0<len(generated)<=72 and 258 not in generated[:-1] and
                256 not in generated and 257 not in generated,"generated IDs")
        eos=generated[-1]==258
        raw=decode_reference(generated[:-1] if eos else generated,vocab)
        try: decoded=raw.decode("utf8"); utf8=True
        except UnicodeDecodeError: decoded=raw.decode("utf8",errors="replace"); utf8=False
        require(decoded==r["text"] and utf8==r["utf8_valid"] and eos==(r["stop_reason"]=="eos"),
                "independent byte decoding/EOS")
        exact=strict_tool_match(task["expected"],decoded) if task["kind"]=="tool" else decoded==task["expected"]
        score=int(eos and utf8 and exact)
        require(r["score"]["success"]==score,"independent exact score")
        teacher=r["teacher_forced"]
        answer=teacher["answer_ids"]
        require(answer[-1]==258 and decode_reference(answer[:-1],vocab).decode("utf8")==task["expected"],
                "reference bytes")
        n=teacher["target_count"]
        require(n==len(answer)>0 and math.isfinite(teacher["sum_nll"]) and
                math.isclose(teacher["sum_nll"]/n,teacher["mean_nll"],rel_tol=1e-11),
                "teacher-forced count")
        require(r["cached_positions"]==len(r["prompt_ids"])+len(generated)-1 and
                r["peak_cache_bytes"]==r["cached_positions"]*2048,"KV bytes")
        scores.append(score);valid.append(utf8);targets.append(n);sums.append(teacher["sum_nll"]);stops.append(eos)
    summary=report["evaluation"]["summary"]
    require(summary["attempts"]==24 and summary["successes"]==sum(scores) and
            summary["valid_utf8_count"]==sum(valid) and summary["eos_count"]==sum(stops) and
            summary["teacher_forced_target_count"]==sum(targets) and
            math.isclose(summary["teacher_forced_mean_nll"],math.fsum(sums)/sum(targets),rel_tol=1e-12),
            "independent aggregate")
    ret=report["ch38_reserved"]
    old_manifest=load(root/"artifacts/ch38/data_manifest.json")
    require({r["id"] for r in ret["records"]}==set(old_manifest["split_document_ids"]["test"]) and
            len(ret["records"])==14,"CH38 reserved IDs")
    nt=sum(r["target_count"] for r in ret["records"])
    require(nt==ret["summary"]["target_count"] and
            math.isclose(math.fsum(r["sum_nll"] for r in ret["records"])/nt,ret["summary"]["mean_nll"],rel_tol=1e-12),
            "CH38 reserved aggregate")
    return {"stage":stage,"exact_correct":sum(scores),"attempts":24,"utf8_valid":sum(valid),
            "eos":sum(stops),"teacher_forced_targets":sum(targets),"ch38_reserved_targets":nt,
            "independent_byte_decodes":len(rows),"independent_exact_scores":len(scores),
            "oracle_greedy_decisions":report["evaluation"]["oracle"]["greedy_decisions"]}

def encode_independent(text,merges):
    ids=list(text.encode("utf8"))
    for token,(a,b) in enumerate(merges,259):
        out=[]; i=0
        while i<len(ids):
            if i+1<len(ids) and (ids[i],ids[i+1])==(a,b):
                out.append(token);i+=2
            else: out.append(ids[i]);i+=1
        ids=out
    return ids

def audit_training_plan(root,cfg):
    from collections import Counter
    merges=load(root/"artifacts/ch38/tokenizer.json")["merges"]
    source=root/"data/ch39"
    counts={}; coverage=0
    for stage in ("sft","dpo"):
        stage_paths={s:source/(f"sft_{s}.jsonl" if stage=="sft" else f"preferences_{s}.jsonl") for s in ("train","val")}
        bysplit={}
        for split,path in stage_paths.items():
            rec=jsonl(path); rec_c={}
            for row in rec:
                if stage=="sft":
                    tokens=sum(len(encode_independent(m["content"],merges))+1 for m in row["messages"] if m["role"]=="assistant")
                    total=sum(len(encode_independent(f"[{m['role']}]\n",merges))+len(encode_independent(m["content"],merges))+1 for m in row["messages"])
                    require(total+1<=256,"SFT context")
                    rec_c[row["id"]]={"examples":1,"assistant_targets":tokens,"valid_targets":total}
                else:
                    chosen=len(encode_independent(row["chosen"],merges))+1
                    rejected=len(encode_independent(row["rejected"],merges))+1
                    prompt=sum(len(encode_independent(f"[{m['role']}]\n",merges))+len(encode_independent(m["content"],merges))+1 for m in row["prompt"])
                    head=len(encode_independent("[assistant]\n",merges))
                    require(prompt+head+1+max(chosen,rejected)<=256,"DPO context")
                    rec_c[row["id"]]={"pairs":1,"chosen_targets":chosen,"rejected_targets":rejected}
            bysplit[split]=rec_c
        plan=cfg["plans"][stage]; totals={}
        def totals_of(ids, lookup):
            t=Counter()
            for rid in ids: t.update(lookup[rid])
            return dict(t)
        for split,lookup in bysplit.items():
            totals[split]=totals_of(lookup,lookup)
        require(totals==plan["observation_per_pass"],"independent target/pair counts")
        require(digest(canonical(plan["data_plan"]))==plan["plan_sha256"],"plan digest")
        windows_total=0
        for e,epoch in enumerate(plan["data_plan"],1):
            require(epoch["epoch"]==e,"epoch numbering")
            ids=[]
            for j,w in enumerate(epoch["windows"],1):
                require(w["window"]==j,"window numbering")
                order=[i for b in w["microbatch_record_ids"] for i in b]
                require(all(0<len(b)<=2 for b in w["microbatch_record_ids"]) and
                        0<len(w["microbatch_record_ids"])<=2,"batch+accumulation")
                require(all(i in bysplit["train"] for i in order),"train-only batch")
                require(totals_of(order,bysplit["train"])=={k:v for k,v in w.items() if k not in ("window","microbatch_record_ids")},
                        "per-window independent targets")
                ids.extend(order);windows_total+=1
            require(Counter(ids)==Counter(bysplit["train"].keys()),"each example once per epoch")
        require(windows_total==plan["planned_updates"],"total windows")
        counts[stage]={"one_pass":totals,"windows":windows_total,"epochs":len(plan["data_plan"])}
        coverage+=windows_total
    return {"stage_counts":counts,"independently_bound_windows":coverage}


def audit(root: Path, bundle: Path):
    ch38=root/"artifacts/ch38"
    require(file_sha(ch38/"terminal.ckpt")==BASE_CHECKPOINT_SHA,"CH38 parent")
    require(file_sha(ch38/"tokenizer.json")==TOKENIZER_SHA,"frozen tokenizer")
    c=load(ch38/"model_config.json")
    cf=root/"configs/capstone/ch39_training.json"
    cfg=load(cf); cfg_sha=file_sha(cf)
    data=audit_data(root)
    plan=audit_training_plan(root,cfg)
    r=load(bundle/"training_report.json")
    require(r["chapter"]==39 and r["status"]=="PASS" and
            r["selection"]=="fixed_terminal_only","report scope")
    require(r["config_sha256"]==r["training_config_sha256"]==cfg_sha and
            r["geometry"]==c and r["parameters"]==918656 and
            r["tokenizer_sha256"]==TOKENIZER_SHA,"training configuration")
    require(r["baseline_evidence_sha256"]==file_sha(bundle/"baseline_evaluation.json"),"base evidence")
    require(r["base"]["model_sha256"]==BASE_MODEL_SHA and
            r["base"]["checkpoint_sha256"]==BASE_CHECKPOINT_SHA,"base lineage")
    require(r["ch38_base_loaded"] and r["ch38_bpe_rebuild_verification"] and
            all(r[k]==0 for k in ("ch39_tokenizer_fit_calls","unrelated_historical_weights_loaded",
                                   "reserved_eval_model_forwards_in_training",
                                   "reserved_eval_tokens_encoded_in_training","test_scoring_in_training")),"reported separation")
    evaluations=[audit_evaluation(root,bundle,"base",BASE_MODEL_SHA,BASE_CHECKPOINT_SHA)]
    stages={}; parent=BASE_CHECKPOINT_SHA; initial=BASE_MODEL_SHA
    for s in ("sft","dpo"):
        cp=read_weights_checkpoint(bundle/(s+".ckpt"),c,s)
        sr=r[s]; ck=sr["checkpoint"]; binding=cp["binding"]
        require(cp["parameters"]==918656 and cp["tensor_members"]==38 and
                cp["all_finite"] and not cp["resumable"],"checkpoint structure")
        require(ck["sha256"]==cp["checkpoint_sha256"] and
                ck["model_sha256"]==cp["model_sha256"] and ck["bytes"]==cp["checkpoint_bytes"] and
                ck["binding"]==binding and ck["weights_only"] and not ck["resumable_training"],"report / checkpoint")
        require(sr["parent_checkpoint_sha256"]==parent and sr["initial_model_sha256"]==initial,"parent lineage")
        require(binding["tokenizer_sha256"]==TOKENIZER_SHA and
                binding[f"{s}_config_sha256"]==cfg_sha and
                binding["dataset_manifest_sha256"]==file_sha(root/"data/ch39/manifest.json"),"checkpoint identities")
        if s=="sft":
            require(binding["base_checkpoint_sha256"]==parent,"SFT parent binding")
        else:
            require(binding["sft_checkpoint_sha256"]==parent and binding["reference_model_sha256"]==initial and
                    sr["reference_model_sha256"]==initial and sr["reference_unchanged"],"DPO reference binding")
        p=cfg["plans"][s]; n=p["planned_updates"]; epochs=p["data_plan"]
        require(n==sr["planned_updates"]==sr["attempted_windows"]==sr["successful_updates"]==len(sr["windows"]) and
                sr["skipped_windows"]==0 and sr["reload_metrics_exact"],"update and reload accounting")
        frozen=[(e["epoch"],w) for e in epochs for w in e["windows"]]
        for i,((epoch,w),actual) in enumerate(zip(frozen,sr["windows"]),1):
            require(actual["epoch"]==epoch and actual["window"]==w["window"] and
                    actual["microbatch_record_ids"]==w["microbatch_record_ids"] and actual["attempt"]==actual["update"]==i and
                    actual["micro_batches"]==actual["processed_micro_batches"]==len(w["microbatch_record_ids"]) and
                    not actual["skipped"] and actual["skip_reason"] is None and
                    all(math.isfinite(actual[k]) for k in ("grad_norm","clipped_grad_norm","lr")),"window accounting")
            target_key, count_key=("target_count","assistant_targets") if s=="sft" else ("pair_count","pairs")
            require(actual[target_key]==w[count_key],"window denominator")
        sums=Counter()
        for _,w in frozen:
            for k,v in w.items():
                if k not in ("window","microbatch_record_ids"): sums[k]+=v
        if s=="sft":
            require(sr["seen_assistant_targets"]==sums["assistant_targets"],"SFT exposure")
        else:
            require(all(sr["seen_"+k]==sums[k] for k in ("pairs","chosen_targets","rejected_targets")),"DPO exposure")
        metric="mean_nll" if s=="sft" else "mean_loss"
        val_key="selected_val_nll" if s=="sft" else "selected_val_loss"
        require(binding["selected_updates"]==n and binding["selected_epoch"]==len(epochs) and
                binding[val_key]==sr["observations"][-1]["val"][metric],"fixed terminal binding")
        stages[s]={**{k:v for k,v in cp.items() if k!="binding"},"windows":n,
                   "exposures":dict(sums),"terminal_validation":binding[val_key]}
        parent=cp["checkpoint_sha256"]; initial=cp["model_sha256"]
        evaluations.append(audit_evaluation(root,bundle,s,initial,parent))
    return {"chapter":39,"status":"PASS","scope":"stdlib independent byte/structure and recorded metric audit; numerical forward and retraining checked separately",
            "training_report_sha256":file_sha(bundle/"training_report.json"),"data":data,"plan":plan,"stages":stages,
            "evaluations":evaluations,"baseline_checkpoint_sha256":BASE_CHECKPOINT_SHA,
            "baseline_model_sha256":BASE_MODEL_SHA,"tokenizer_sha256":TOKENIZER_SHA}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--bundle",type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    result=audit(a.root,a.bundle or a.root/"artifacts/ch39")
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("CH39 independent audit PASS: 76 FP32 weight tensors, 130 windows, 72 evaluations")
