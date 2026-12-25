"""CH23: an independent audit with the standard library only.

It rebuilds the packing plan, the batches, the fingerprints and the number calculations from the files,
and decodes the checkpoint's description at the byte level, without importing PyTorch
or running the model; the held-out test is tokenized by the audit only after its final report
exists and is checked to belong to the fixed selection point.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import struct
import zipfile

# independent audit calculations from CH22 that import no part of the model.
from audit_ch22 import (ROOT, canonical, close, compare_epoch_csv, csv_rows, eq,
                       evaluation, load, meta, parse, require, same_summary,
                       schedule_lr, sha, summarize, verify_meta)

WINDOWS = [8, 8, 8, 8, 8, 7, 8, 8, 7, 8, 8, 8]
TRAIN_TARGETS = 11522
VAL_TARGETS = 1452
PARAMETERS = 147776
CONFIG_HASH = "2723fbed0dc13cff162f0b048a0deff39512013304a9c22f7ff45c3f205bd97c"
ORDER_HASH = "f49718ad1c55d761f88bfd46cb023263d08bc6ffe38980b34648a049ec361275"


def hex64(x):
    return type(x) is str and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def independent_bpe():
    tokenizer = load(ROOT / "artifacts/tokenizer_ch02.json")
    eq(tokenizer["special_tokens"], {"bos":257,"eos":258,"pad":256}, "special tokens")
    merges = [(259+i,a,b) for i,(a,b) in enumerate(tokenizer["merges"])]
    eq(tokenizer["vocab_size"], 259+len(merges), "vocabulary size")
    eq(tokenizer["vocab_size"],768,"frozen vocabulary")
    table = {i:bytes([i]) for i in range(256)}
    for i,a,b in merges:
        table[i] = table[a]+table[b]

    def encode(raw):
        # BPE rules are applied by rank, and each new merge ID is larger than those before it.
        seq = list(raw)
        for i,a,b in merges:
            out = []
            p = 0
            while p < len(seq):
                if p+1 < len(seq) and seq[p] == a and seq[p+1] == b:
                    out.append(i)
                    p += 2
                else:
                    out.append(seq[p])
                    p += 1
            seq = out
        eq(b"".join(table[i] for i in seq), raw, "BPE byte roundtrip")
        return seq
    return encode


def data_layout(report):
    frozen = report["frozen_data"]
    contract = ROOT/"configs/data/ch04.json"
    eq(sha(contract.read_bytes()),frozen["contract_sha256"],"data contract hash")
    body = load(contract)
    eq(body["sha256"],frozen["artifact_hashes"],"frozen hash registry")
    for path, want in body["sha256"].items():
        eq(sha((ROOT/path).read_bytes()),want,f"frozen artifact {path}")
    eq(frozen["test_model_evaluations"],0,"training test evaluations")
    eq(frozen["test_tokens_encoded"],0,"training test tokens")
    eq(frozen["document_and_group_ids_disjoint"],True,"disjoint report")
    cfg = report["config"]["batching"]
    chunk, context = cfg["chunk_length"], cfg["context_length"]
    encode = independent_bpe()
    all_docs, ids, groups, layouts, budgets = {}, {}, {}, {}, {}
    for split in ("train","val","test"):
        docs = [parse(line) for line in (ROOT/f"data/ch02/prepared/{split}.jsonl").
                read_bytes().splitlines() if line]
        ids[split] = {d["id"] for d in docs}
        groups[split] = {d["group_id"] for d in docs}
        eq(len(docs),len(ids[split]),"unique document IDs")
        eq(len(docs),body["counts"][split],"contract doc count")
        eq(len(docs),frozen["split_document_counts"][split],"reported doc count")
        eq(sha(canonical(sorted(ids[split]))),frozen["split_id_sha256"][split],"split ID digest")
        all_docs[split] = docs
        if split == "test":
            # Test encoding only in heldout_audit(), after report provenance check.
            continue
        layouts[split], budgets[split] = build_layout(docs,split,encode,chunk,context,cfg["pack"])
        eq(len(layouts[split]),frozen[f"{split}_rows"],"packed row budget")
    for a,b in (("train","val"),("train","test"),("val","test")):
        require(not(ids[a]&ids[b] or groups[a]&groups[b]),"split leakage")
    eq(budgets["train"]["target_count"],TRAIN_TARGETS,"train targets")
    eq(budgets["val"]["target_count"],VAL_TARGETS,"val targets")
    eq(frozen["train_targets_per_epoch"],TRAIN_TARGETS,"reported train budget")
    eq(frozen["val_targets_per_pass"],VAL_TARGETS,"reported val budget")
    return layouts,budgets,all_docs,encode


def build_layout(docs,split,encode,chunk,context,pack):
    by_doc = {}
    language_counts = Counter()
    segments, all_bytes, all_targets = [],0,0
    for doc in docs:
        raw = doc["text"].encode("utf-8")
        tokens = encode(raw)
        n = len(tokens)+1
        x,y = [257]+tokens,tokens+[258]
        parts = [{"doc_id":doc["id"],"offset":start,"doc_target_count":n,
                  "input_ids":x[start:start+chunk],"labels":y[start:start+chunk],
                  "split":split} for start in range(0,n,chunk)]
        by_doc[doc["id"]] = (doc,raw,parts)
        segments.extend(parts)
        all_bytes += len(raw)
        all_targets += n
        language_counts[doc["language"]] += n
    fingerprint = hashlib.sha256((split+"\n").encode())
    for doc_id in sorted(by_doc):
        doc,raw,parts = by_doc[doc_id]
        for s in parts:
            payload = [doc_id,s["offset"],s["doc_target_count"],s["input_ids"],
                       s["labels"],doc["language"]]
            fingerprint.update(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode())
            fingerprint.update(b"\n")
        fingerprint.update(hashlib.sha256(raw).digest())
    # next-fit packing in the original order of the documents.
    rows,current,length = [],[],0
    for s in segments:
        n = len(s["labels"])
        require(0<n<=context,"segment length")
        if current and (not pack or length+n>context):
            rows.append({"segments":current})
            current,length = [],0
        current.append(s)
        length += n
    if current:
        rows.append({"segments":current})
    return rows,{"documents":len(docs),"utf8_bytes":all_bytes,"target_count":all_targets,
                 "content_target_count":all_targets-len(docs),
                 "language_target_counts":dict(language_counts),
                 "fingerprint":fingerprint.hexdigest()}


def row_length(row):
    return sum(len(s["labels"]) for s in row["segments"])


def batch_groups(rows, cfg, epoch, shuffle):
    order = list(range(len(rows)))
    if shuffle:
        seed = cfg["data_order_seed"]
        local = int.from_bytes(hashlib.sha256(f"{seed}:{epoch}".encode("ascii")).digest(),"big")
        random.Random(local).shuffle(order)
    result,current,max_len = [],[],0
    b = cfg["batching"]
    for r in order:
        length = row_length(rows[r])
        next_max = max(max_len,length)
        if current and (len(current)+1>b["max_batch_size"] or
                        (len(current)+1)*next_max>b["max_slots"]):
            result.append(current)
            current,max_len = [],0
        current.append(rows[r])
        max_len = max(max_len,length)
    if current:
        result.append(current)
    return result


def batch_payload(rows):
    t = max(map(row_length,rows))
    fields = {key:[] for key in ("input_ids","labels","valid_mask","segment_ids","position_ids",
                                  "lengths")}
    for row in rows:
        x,y,sids,pids = [],[],[],[]
        for sid,s in enumerate(row["segments"]):
            n = len(s["labels"])
            x.extend(s["input_ids"])
            y.extend(s["labels"])
            sids += [sid]*n
            pids += list(range(n))
        n = len(x)
        pad = t-n
        fields["input_ids"].append(x+[256]*pad)
        fields["labels"].append(y+[-100]*pad)
        fields["valid_mask"].append([True]*n+[False]*pad)
        fields["segment_ids"].append(sids+[-1]*pad)
        fields["position_ids"].append(pids+[-1]*pad)
        fields["lengths"].append(n)
    return {"rows":rows,"vocab_size":768,"split":"train",
            "target_count":sum(fields["lengths"]),"tensors":fields}


def independent_plan(rows, cfg):
    h = hashlib.sha256(b"CH21/window-plan/v1\0")
    def add(v):
        raw = canonical(v)
        h.update(len(raw).to_bytes(8,"big"))
        h.update(raw)
    plans, stats, costs = [],[],[]
    for e in range(cfg["epochs"]):
        batches = batch_groups(rows,cfg,e,True)
        k = cfg["accumulation_steps"]
        windows = [batches[i:i+k] for i in range(0,len(batches),k)]
        add(["epoch",e])
        current_plan, current_costs = [],[]
        for w,group in enumerate(windows):
            add(["window",w])
            micros,slots = [],0
            for batch in group:
                payload = batch_payload(batch)
                add(payload)
                micros.append(payload["target_count"])
                slots += len(batch) * len(payload["tensors"]["labels"][0])
            add(["end-window",len(group)])
            current_plan.append(micros)
            current_costs.append({"micro_batches":len(micros),"target_tokens":sum(micros),
                                  "padded_slots":slots})
        add(["end-epoch",len(windows)])
        plans.append(current_plan)
        costs.append(current_costs)
        stats.append({"epoch":e+1,"windows":len(windows),"micro_batches":len(batches),
                      "targets":sum(sum(c) for c in current_plan),
                      "tail_micro_batches":len(current_plan[-1]),
                      "tail_targets":sum(current_plan[-1])})
    return h.hexdigest(),plans,stats,costs


def audit_training(report, history, epochs, budgets, layouts):
    config = report["config"]
    eq(config["epochs"],12,"training epochs")
    eq(config["seed"],2028,"model seed")
    eq(config["data_order_seed"],2026,"data order seed")
    eq(config["selection"],{"metric":"val_mean_nll","direction":"min","eligible_epochs":"1..12",
                            "ties":"earliest","early_stopping":False},"selection policy")
    h,plans,stats,costs = independent_plan(layouts["train"],config)
    eq(h,ORDER_HASH,"independent window plan hash expected")
    eq(h,report["data_plan"]["order_sha256"],"recorded plan hash")
    eq([len(w) for w in plans],WINDOWS,"independent windows per epoch")
    eq(report["data_plan"]["windows_per_epoch"],WINDOWS,"report windows per epoch")
    eq(report["data_plan"]["epochs"],stats,"per-epoch plan stats")
    eq(len(history),94,"window CSV rows")
    eq(len(epochs),13,"epoch CSV rows including baseline")
    eq(report["history"]["rows"],94,"report history count")
    eq(report["epochs_csv"]["rows"],13,"report epoch rows")
    eq(report["data_plan"]["planned_windows"],94,"planned windows")
    eq(report["data_plan"]["planned_targets"],TRAIN_TARGETS*12,"planned targets")
    run = report["run"]
    eq(run["seed"],config["seed"],"run seed")
    eq(run["parameter_count"],PARAMETERS,"train parameters")
    expected_hash = sha(canonical({"config_sha256":report["config_sha256"],"seed":config["seed"],
                                   "lr":config["lr"],"selection":config["selection"]}))
    binding = run["binding"]
    eq(binding["data_sha256"],report["frozen_data"]["contract_sha256"],"binding data")
    eq(binding["order_sha256"],h,"binding order")
    eq(binding["windows_per_epoch"],WINDOWS,"binding windows")
    eq(binding["run_sha256"],expected_hash,"binding run")
    eq(binding["config"],report["model"],"binding model profile")
    eq(run["schedule"],{"total_steps":94,"warmup_steps":config["optimizer"]["warmup_steps"],
                        **config["lr"]},"schedule")
    obs = run["observations"]
    eq([o["epoch"] for o in obs],list(range(13)),"observations epoch order")
    eq([r["epoch"] for r in epochs],list(range(13)),"CSV epoch order")
    eq(len(run["selection_trace"]),12,"candidate trace length")
    current,success_count,updated,skipped,clipped = 0,0,0,0,0
    best = math.inf
    selected_candidates = []
    for e,(o,ep_row) in enumerate(zip(obs,epochs)):
        eq(ep_row["seed"],config["seed"],"epoch CSV seed")
        eq(ep_row["arm"],"ch23_fixed","epoch CSV arm")
        for split in ("train","val"):
            evaluation(split,o[split],budgets[split])
            eq(o[split]["batches"],len(batch_groups(layouts[split],config,0,False)),
               "fixed evaluation batch count")
        if e == 0:
            eq(o["windows"],None,"baseline windows")
            compare_epoch_csv(ep_row,o)
            continue
        group = history[current:current+len(plans[e-1])]
        for w,(row,micros) in enumerate(zip(group,plans[e-1]),1):
            current += 1
            eq(row["epoch"],e,"window epoch")
            eq(row["window"],w,"within-epoch window")
            eq(row["seed"],config["seed"],"history seed")
            eq(row["attempt"],current,"attempt clock")
            observed_micros = [int(v) for v in row["micro_target_counts"].split(";")]
            eq(observed_micros,micros,"independent microbatch target counts")
            eq(row["target_count"],sum(micros),"window target count")
            eq(row["micro_batches"],len(micros),"window microbatch count")
            eq(row["tail"],len(micros)<config["accumulation_steps"],"tail flag")
            close(row["lr"],schedule_lr(run["schedule"],success_count+1),"LR success clock")
            if row["skipped"]:
                eq(row["update"],None,"skip update")
            else:
                success_count += 1
                eq(row["update"],success_count,"success update")
        aggregate = summarize(group,config["max_grad_norm"])
        same_summary(o["windows"],aggregate)
        updated += aggregate["updated_target_count"]
        skipped += aggregate["skipped_windows"]
        clipped += aggregate["clipped_windows"]
        compare_epoch_csv(ep_row,o)
        trace = run["selection_trace"][e-1]
        eq(trace["epoch"],e,"candidate epoch")
        eq(trace["val_nll"],o["val"]["mean_nll"],"candidate NLL")
        improves = trace["val_nll"] < best
        eq(trace["selected_at_epoch"],improves,"candidate selected flag")
        if improves:
            best = trace["val_nll"]
            selected_candidates.append(e)
        eq(trace["cursor"],{"epoch":e,"next_window":0},"candidate cursor")
        eq(trace["successful_updates"],success_count,"candidate update clock")
        eq(trace["attempted_windows"],current,"candidate attempt clock")
        require(hex64(trace["candidate_sha256"]) and hex64(trace["model_sha256"]),
                "candidate digest syntax")
        require(type(trace["candidate_bytes"]) is int and trace["candidate_bytes"]>0,
                "candidate byte size")
    eq(current,94,"all windows processed")
    eq(run["attempted_windows"],current,"run attempt count")
    eq(run["successful_updates"],success_count,"run success count")
    eq(run["skipped_windows"],skipped,"run skip count")
    eq(run["attempted_targets"],TRAIN_TARGETS*12,"all attempted targets")
    eq(run["updated_targets"],updated,"all updated targets")
    eq(run["skipped_targets"],TRAIN_TARGETS*12-updated,"all skipped targets")
    eq(run["approximate_training_flops_6PD"],6*PARAMETERS*updated,"6PD heuristic")
    eq(run["final_cursor"],{"epoch":12,"next_window":0},"terminal cursor")
    require(hex64(run["initial_model_sha256"]),"initial model hash")
    eq(run["final_model_sha256"],run["selection_trace"][-1]["model_sha256"],"last epoch weight hash")
    require(run["final_model_sha256"]!=run["initial_model_sha256"],"trained weight digest changed")
    best_diag = min(obs,key=lambda o:(o["val"]["mean_nll"],o["epoch"]))
    eq(run["diagnosis"]["best_epoch"],best_diag["epoch"],"CH22 diagnostic best epoch")
    close(run["diagnosis"]["best_val_nll"],best_diag["val"]["mean_nll"],"CH22 diagnostic NLL")
    minimum = min(obs[1:],key=lambda o:(o["val"]["mean_nll"],o["epoch"]))
    selected = minimum["epoch"]
    eq(selected,selected_candidates[-1],"incremental and offline selection")
    chosen = report["checkpoint"]
    trace = run["selection_trace"][selected-1]
    eq(chosen["selected_epoch"],selected,"selected epoch")
    eq(chosen["selection"],config["selection"],"selection rule")
    eq(chosen["binding"],binding,"selected binding")
    eq(chosen["restored_weights_metrics_generation_exact"],True,"reported restore equivalence")
    for key in ("model_sha256","cursor","successful_updates","attempted_windows","val_nll"):
        eq(chosen[key],trace[key],"selected "+key)
    eq(chosen["sha256"],trace["candidate_sha256"],"selected checkpoint digest")
    eq(chosen["bytes"],trace["candidate_bytes"],"selected checkpoint size")
    require(chosen["successful_updates"]>0 and chosen["model_sha256"]!=run["initial_model_sha256"],
            "selected model underwent effective training")
    terminal = report["terminal_checkpoint"]
    eq(terminal is None,selected==12,"terminal retention policy")
    if terminal is not None:
        last = run["selection_trace"][-1]
        eq(terminal["epoch"],12,"terminal checkpoint epoch")
        for key in ("model_sha256","cursor","successful_updates","attempted_windows"):
            eq(terminal[key],last[key],"terminal "+key)
        eq(terminal["sha256"],last["candidate_sha256"],"terminal file digest")
        eq(terminal["bytes"],last["candidate_bytes"],"terminal file size")
    return {"epochs":12,"windows":94,"successful_updates":success_count,
            "skipped_windows":skipped,"updated_targets":updated,"clipped_windows":clipped,
            "approximate_training_flops_6PD":6*PARAMETERS*updated,
            "selected_epoch":selected,"selected_val_nll":best,
            "selected_candidate_epochs":selected_candidates,
            "independent_order_sha256":h},costs


def expected_shapes(model):
    d = model["d_model"]
    f = model["ffn_hidden_dim"]
    kv = model["n_kv_heads"]*model["head_dim"]
    shapes = {"token_embedding.weight":[model["vocab_size"],d],"final_norm.weight":[d]}
    for i in range(model["n_layers"]):
        p = f"blocks.{i}."
        shapes.update({p+"attention.out_weight":[d,d],
                       p+"attention.qkv.q_weight":[d,d],
                       p+"attention.qkv.k_weight":[kv,d],
                       p+"attention.qkv.v_weight":[kv,d],
                       p+"ffn.up_weight":[f,d],p+"ffn.gate_weight":[f,d],
                       p+"ffn.down_weight":[d,f],
                       p+"norm1.weight":[d],p+"norm2.weight":[d]})
    return shapes


def audit_checkpoint(path, report, selected=True):
    dtypes = {"float32":("f",4),"uint8":("B",1)}
    expected_members = {"manifest.json","metadata.json"}
    tensors = {}
    with zipfile.ZipFile(path) as archive:
        eq(archive.testzip(),None,"ZIP CRC")
        names = archive.namelist()
        eq(len(names),len(set(names)),"unique ZIP members")
        require(all(z.compress_type==zipfile.ZIP_STORED for z in archive.infolist()),
                "ZIP payload stored raw")
        manifest = parse(archive.read("manifest.json"))
        eq(manifest["format"],"arabic_llm.training_checkpoint","manifest format")
        eq(manifest["version"],1,"manifest version")
        eq(manifest["byte_order"],"little","checkpoint byte order")
        raw_meta = archive.read("metadata.json")
        md = parse(raw_meta)
        eq(manifest["metadata"]["nbytes"],len(raw_meta),"metadata bytes")
        eq(manifest["metadata"]["sha256"],sha(raw_meta),"metadata digest")
        for idx,desc in enumerate(manifest["tensors"]):
            member,name,dtype = desc["member"],desc["name"],desc["dtype"]
            eq(member,f"tensor-{idx:06d}.bin","tensor member name")
            require(member not in expected_members and name not in tensors,"duplicate tensor")
            expected_members.add(member)
            require(dtype in dtypes and all(type(x) is int and x>0 for x in desc["shape"]),
                    "raw dtype/shape")
            code,stride = dtypes[dtype]
            n = math.prod(desc["shape"])
            raw = archive.read(member)
            eq(len(raw),desc["nbytes"],"payload bytes")
            eq(len(raw),n*stride,"shape*dtype bytes")
            eq(sha(raw),desc["sha256"],"payload hash")
            for (v,) in struct.iter_unpack("<"+code,raw):
                require(math.isfinite(v),f"nonfinite tensor {name}")
                if name.startswith("moment2/"):
                    require(v>=0,"nonnegative second moment")
            tensors[name] = {**desc,"elements":n}
        eq(set(names),expected_members,"exact file inventory")
        eq(list(tensors),sorted(tensors),"canonical tensor names")
    eq(md["format"],"arabic_llm.training_checkpoint.ch21.v1","metadata format")
    weights = {n[6:]:d for n,d in tensors.items() if n.startswith("model/")}
    moments = [{n[8:]:d for n,d in tensors.items() if n.startswith(prefix)}
               for prefix in ("moment1/","moment2/")]
    shapes = expected_shapes(report["model"])
    eq({k:v["shape"] for k,v in weights.items()},shapes,"model parameter shape contract")
    eq(sum(p["elements"] for p in weights.values()),PARAMETERS,"raw model parameter count")
    eq(len(weights),20,"unique parameter tensors")
    for name,w in weights.items():
        eq(w["dtype"],"float32","model dtype")
        for m in moments:
            eq(set(m),set(weights),"Adam state parameter names")
            eq(m[name]["dtype"],"float32","moment dtype")
            eq(m[name]["shape"],w["shape"],"moment shape")
    rng = tensors["rng/torch_cpu"]
    eq(rng["dtype"],"uint8","CPU RNG bytes")
    require(rng["nbytes"]>0,"CPU RNG nonempty")
    eq(len(tensors),61,"all expected tensor count")
    model_sha = sha(canonical({k:{"shape":v["shape"],"dtype":"torch."+v["dtype"],
                                  "sha256":v["sha256"]} for k,v in weights.items()}))
    chosen = report["checkpoint"] if selected else report["terminal_checkpoint"]
    cfg = report["config"]
    state = md["engine"]
    eq(md["binding"],report["run"]["binding"],"checkpoint binding")
    eq(md["cursor"],chosen["cursor"],"checkpoint cursor")
    eq(state["attempted_windows"],chosen["attempted_windows"],"checkpoint attempted")
    eq(state["completed_updates"],chosen["successful_updates"],"checkpoint successful")
    eq(state["accumulation_steps"],cfg["accumulation_steps"],"accumulation setting")
    eq(state["precision"],cfg["precision"],"precision")
    eq(state["max_grad_norm"],cfg["max_grad_norm"],"clip setting")
    eq(state["scaler"],None,"CPU FP32 scaler absent")
    eq(state["schedule"],report["run"]["schedule"],"checkpoint schedule")
    eq(md["optimizer"]["steps"],{k:state["completed_updates"] for k in weights},"optimizer clocks")
    eq(md["model"]["trainable"],{k:True for k in weights},"trainable state")
    eq(md["model"]["backend"],cfg["backend"],"backend")
    owned = [p for g in md["optimizer"]["groups"] for p in g["params"]]
    eq(set(owned),set(weights),"optimizer ownership")
    eq(len(owned),len(weights),"optimizer unique ownership")
    for g in md["optimizer"]["groups"]:
        for opt in ("eps","betas","weight_decay"):
            eq(g[opt],cfg["optimizer"][opt],"optimizer setting "+opt)
        close(g["lr"],schedule_lr(state["schedule"],state["completed_updates"]),"checkpoint LR")
    eq(model_sha,chosen["model_sha256"],"model weight digest")
    return {"zip_members":len(names),"tensors":len(tensors),"model_tensors":len(weights),
            "model_parameters":PARAMETERS,"moments_first":len(moments[0]),"moments_second":len(moments[1]),
            "metadata_sha256":sha(raw_meta),"model_sha256":model_sha,"rng_bytes":rng["nbytes"],
            "tensor_payload_bytes":sum(t["nbytes"] for t in tensors.values()),
            "attempted_windows":state["attempted_windows"],
            "completed_updates":state["completed_updates"],"cursor":md["cursor"]}


def heldout_audit(directory, report, checkpoint, docs, encode):
    # open this report first and check its link to the chosen training file before tokenizing the test text.
    path = directory/"ch23_heldout_report.json"
    held = load(path)
    eq(held["status"],"PASS","heldout status")
    eq(held["chapter"],23,"heldout chapter")
    eq(held["split"],"test","heldout split")
    eq(held["evaluation_passes"],1,"reported heldout passes")
    selected = report["checkpoint"]
    verify_meta(directory/"ch23_train_report.json",held["training_report"])
    verify_meta(directory/"ch23_pretrained.ckpt",held["selected_checkpoint"])
    eq(held["selected_epoch"],selected["selected_epoch"],"heldout selected epoch")
    eq(held["selected_val_nll"],selected["val_nll"],"heldout selected val")
    eq(held["model_sha256_before"],checkpoint["model_sha256"],"heldout pre model hash")
    eq(held["model_sha256_after"],checkpoint["model_sha256"],"heldout post model hash")
    eq(held["weights_unchanged"],True,"heldout weights unchanged evidence")
    eq(held["frozen_data_contract_sha256"],report["frozen_data"]["contract_sha256"],"heldout contract")
    eq(held["test_document_count"],len(docs),"heldout doc count")
    eq(held["test_group_count"],len({d["group_id"] for d in docs}),"heldout groups")
    eq(held["test_document_ids_sha256"],sha(canonical(sorted(d["id"] for d in docs))),"heldout doc IDs")
    eq(held["test_document_ids_sha256"],report["frozen_data"]["split_id_sha256"]["test"],
       "heldout split ID digest matches predeclared")
    cfg = report["config"]["batching"]
    rows,budget = build_layout(docs,"test",encode,cfg["chunk_length"],cfg["context_length"],cfg["pack"])
    eq(held["packed_rows"],len(rows),"heldout packed row count")
    evaluation("test",held["metrics"],budget)
    eq(held["metrics"]["batches"],
       len(batch_groups(rows,report["config"],0,False)),"heldout batch count")
    return {"report_sha256":sha(path.read_bytes()),"selected_checkpoint_sha256":selected["sha256"],
            "reported_evaluation_passes":1,"independent_packed_rows":len(rows),"budget":budget,
            "mean_nll":held["metrics"]["mean_nll"],"perplexity":held["metrics"]["perplexity"],
            "content_bits_per_byte":held["metrics"]["content_bpb"]["bits_per_byte"],
            "recorded_weights_unchanged":True}


def parameter_formula(m):
    d,f,kv = m["d_model"],m["ffn_hidden_dim"],m["n_kv_heads"]*m["head_dim"]
    embed = m["vocab_size"]*d
    return embed+(0 if m["tie_embeddings"] else embed)+m["n_layers"]*(2*d*d+2*kv*d+3*d*f+2*d)+d


def audit_profile(path,report,costs,history):
    p = load(path)
    eq(p["chapter"],23,"profile chapter")
    eq(p["deterministic_timing"],False,"timing uncertainty")
    eq(p["separate_from_training_artifacts"],True,"timing separation")
    eq(p["sequential_fresh_process_repeats"],3,"profile repeats")
    repeats = p["repeat_runs"]
    eq(len(repeats),3,"repeat count")
    measured = costs[1]
    n = sum(c["target_tokens"] for c in measured)
    slots = sum(c["padded_slots"] for c in measured)
    micros = sum(c["micro_batches"] for c in measured)
    eq(n,TRAIN_TARGETS,"profile target budget")
    rows = [row for row in history if row["epoch"]==2]
    window_trace = [{k:v for k,v in row.items() if k not in
                     ("seed","epoch","window","tail","micro_target_counts")} for row in rows]
    trace_sha = sha(canonical(window_trace))
    params = parameter_formula(report["model"])
    eq(params,PARAMETERS,"analytical tiny count")
    rp = parameter_formula(load(ROOT/"configs/model/reference_frozen.json"))
    eq(rp,12884352,"analytical reference count")
    values = []
    for repeat in repeats:
        eq(repeat["config_sha256"],report["config_sha256"],"profile config binding")
        eq(repeat["order_sha256"],report["data_plan"]["order_sha256"],"profile order")
        eq(repeat["window_costs"],measured,"independent padded slot and target plan")
        eq(repeat["repeat_trace_sha256"],trace_sha,"profile trace equals main epoch 2 trace")
        eq(repeat["end_model_sha256"],report["run"]["selection_trace"][1]["model_sha256"],
           "profile end weights equal training epoch 2")
        eq(repeat["policy"]["test_model_evaluations"],0,"profile test evaluation")
        eq(repeat["policy"]["test_tokens_encoded"],0,"profile test tokens")
        seconds,cpu = repeat["wall_time_seconds"],repeat["process_cpu_time_seconds"]
        require(math.isfinite(seconds) and seconds>0 and math.isfinite(cpu) and cpu>0,"profile time")
        close(repeat["process_cpu_to_wall_ratio"],cpu/seconds,"CPU/wall ratio")
        rates = repeat["rates"]
        for key,val in (("successful_updates",8),("target_tokens",n),("padded_slots",slots),
                        ("padding_slots",slots-n),("micro_batches",micros)):
            eq(rates[key],val,"profile tally "+key)
        for key,val in (("target_tokens_per_second",n/seconds),("padded_slots_per_second",slots/seconds),
                        ("updates_per_second",8/seconds),("target_fraction_of_slots",n/slots)):
            close(rates[key],val,"profile rate "+key)
        logical = repeat["logical_tensor_payload"]
        eq(logical["parameter_elements"],params,"logical parameter count")
        for key in ("weights_bytes","gradients_bytes","adam_first_moment_bytes","adam_second_moment_bytes"):
            eq(logical[key],4*params,"logical bytes "+key)
        eq(logical["weight_gradient_adam_total_bytes"],16*params,"training tensor bytes")
        ref = repeat["reference_fp32_analytic_not_executed"]
        eq(ref["parameter_elements"],rp,"logical reference budget")
        eq(ref["weights_gradients_moments"],16*rp,"logical reference memory")
        rss = repeat["memory_rss"]["after_measurement_before_accounting"]
        values.append({"wall_time_seconds":seconds,"process_cpu_time_seconds":cpu,
                       "process_cpu_to_wall_ratio":cpu/seconds,
                       "target_tokens_per_second":n/seconds,"padded_slots_per_second":slots/seconds,
                       "updates_per_second":8/seconds,
                       "lifetime_peak_rss_kib_through_measurement":rss["peak_rss_kib"],
                       "current_rss_kib_after_measurement":rss["current_rss_kib"]})
    eq(set(p["summary_min_median_max"]),set(values[0]),"all profile summary statistics")
    for key,summary in p["summary_min_median_max"].items():
        series = [v[key] for v in values]
        for name,value in (("min",min(series)),("median",statistics.median(series)),("max",max(series))):
            close(summary[name],value,"profile summary "+key+"/"+name)
    return {"repeats":3,"timing_is_nondeterministic":True,"independent_targets":n,
            "independent_padded_slots":slots,"independent_micro_batches":micros,
            "trace_equals_main_epoch2":True,
            "summary_min_median_max":p["summary_min_median_max"]}


def audit(directory):
    path = directory/"ch23_train_report.json"
    report = load(path)
    eq(report["chapter"],23,"training report chapter")
    eq(report["status"],"PASS","training report status")
    config = ROOT/"configs/tensor/ch23.json"
    eq(sha(config.read_bytes()),CONFIG_HASH,"predeclared config digest")
    eq(sha(config.read_bytes()),report["config_sha256"],"recorded config digest")
    eq(load(config),report["config"],"config body")
    profile = ROOT/report["config"]["profile"]
    eq(sha(profile.read_bytes()),report["profile_sha256"],"profile digest")
    eq(load(profile),report["model"],"profile body")
    names = {"ch23_history.csv":"history","ch23_epochs.csv":"epochs_csv",
             "ch23_pretrained.ckpt":"checkpoint","ch23_generations.json":"generations"}
    for name,field in names.items():
        verify_meta(directory/name,report[field])
    layouts,budgets,docs,encode = data_layout(report)
    history = csv_rows(directory/"ch23_history.csv")
    epochs = csv_rows(directory/"ch23_epochs.csv")
    training,costs = audit_training(report,history,epochs,budgets,layouts)
    checkpoint = audit_checkpoint(directory/"ch23_pretrained.ckpt",report)
    terminal = None
    if report["terminal_checkpoint"] is not None:
        verify_meta(directory/"ch23_terminal.ckpt",report["terminal_checkpoint"])
        terminal = audit_checkpoint(directory/"ch23_terminal.ckpt",report,selected=False)
    else:
        require(not (directory/"ch23_terminal.ckpt").exists(),"unexpected terminal file")
    gen = load(directory/"ch23_generations.json")
    eq(gen["seed"],report["config"]["seed"],"generation seed")
    eq(gen["selected_epoch"],training["selected_epoch"],"generation selected epoch")
    eq(gen["checkpoint_sha256"],report["checkpoint"]["sha256"],"generation file binding")
    eq(gen["live_and_loaded_exact"],True,"generation restore evidence")
    eq(len(gen["before"]),4,"initial generation probes")
    eq(len(gen["after_loaded_checkpoint"]),4,"selected generation probes")
    heldout = heldout_audit(directory,report,checkpoint,docs["test"],encode)
    resource_path = directory/"ch23_resource_profile.json"
    profile_result = audit_profile(resource_path,report,costs,history) if resource_path.exists() else None
    artifacts = [path,*(directory/name for name in names),directory/"ch23_heldout_report.json"]
    if terminal is not None:
        artifacts.append(directory/"ch23_terminal.ckpt")
    if profile_result is not None:
        artifacts.append(resource_path)
    return {"status":"PASS","chapter":23,"reader":"Python standard library only",
            "files":[meta(path) for path in artifacts],
            "window_rows":94,"epoch_rows":13,"fixed_train_val_evaluations":26,
            "training":training,"train_val_token_budgets":budgets,
            "checkpoint":checkpoint,"terminal_checkpoint":terminal,"heldout":heldout,
            "resource_profile":profile_result,"training_report_test_evaluations":0,
            "training_report_test_tokens_encoded":0,
            "audit_test_model_evaluations":0,
            "scope":["Independently recomputes BPE tokens, document and byte budgets, fingerprints, packing, complete window plan, clocks and arithmetic.",
                     "Checks ZIP CRC and every raw tensor's size, hash, dtype, shape, finiteness, optimizer clocks and selected model weight digest.",
                     "Heldout test tokens recomputed only after final heldout report provenance is verified; no model inference in this audit.",
                     "Reported one-time heldout execution, unchanged weights and generation restoration are checked for evidence consistency; model execution is not repeated.",
                     "Discarded candidate checkpoint hashes are covered by recorded selection trace, not independently opened.",
                     "Throughput and RSS are reported separately and checked arithmetically; no performance timings are rerun here."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    result = audit(args.artifacts)
    out = args.output or args.artifacts/"ch23_independent_audit.json"
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS independent CH23 audit: 94 windows, 13 epoch rows, 26 train/val evaluations, 147776 raw model parameters, one reported heldout pass")
    print("SHA-256",sha(out.read_bytes()))


if __name__ == "__main__":
    main()
