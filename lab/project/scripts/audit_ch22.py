"""CH22 — independent, standard-library-only audit of released artifacts.

Recompute arithmetic, byte and token budgets, checkpoint payload/hash checks.
This does not rerun model inference, training, generation, or the injected fault;
those have separate reproducibility scripts. Never encode or score test text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def unique(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON key")
        out[k] = v
    return out


def parse(raw):
    def reject(constant):
        raise ValueError(f"nonfinite JSON constant: {constant}")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def load(path):
    return parse(path.read_bytes())


def meta(path):
    raw = path.read_bytes()
    return {"filename": path.name, "sha256": sha(raw), "bytes": len(raw)}


def verify_meta(path, expected):
    require(all(expected.get(k) == v for k, v in meta(path).items()),
            f"file hash/size mismatch: {path.name}")


def close(actual, expected, label):
    require(type(actual) in (int, float) and math.isfinite(actual) and
            math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), label)


def eq(actual, expected, label):
    require(actual == expected, f"{label}: expected {expected!r}, got {actual!r}")


def scalar(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except (ValueError, TypeError):
        try:
            f = float(value)
            require(math.isfinite(f), "nonfinite CSV numeric")
            return f
        except (ValueError, TypeError):
            return value


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and len(set(reader.fieldnames)) ==
                len(reader.fieldnames), "duplicate/missing CSV fields")
        rows = []
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()),
                    "irregular CSV row")
            rows.append({k: (v if k == "micro_target_counts" else scalar(v))
                         for k, v in row.items()})
    return rows


def split_stats(report):
    frozen = report["frozen_data"]
    contract_path = ROOT / "configs/data/ch04.json"
    eq(sha(contract_path.read_bytes()), frozen["contract_sha256"], "data contract hash")
    contract = load(contract_path)
    eq(contract["sha256"], frozen["artifact_hashes"], "frozen artifacts registry")
    for path, expected in contract["sha256"].items():
        eq(sha((ROOT / path).read_bytes()), expected, f"artifact SHA {path}")
    # Re-encode train/val independently by applying merge rules in rank order.
    # Earlier merges cannot involve newly assigned IDs from later merges.
    t = load(ROOT / "artifacts/tokenizer_ch02.json")
    new_ids = [(259 + i, a, b) for i, (a, b) in enumerate(t["merges"])]
    eq(t["vocab_size"], 259 + len(new_ids), "tokenizer size")
    eq(t["special_tokens"], {"bos": 257, "eos": 258, "pad": 256}, "special IDs")
    byte_table = {i: bytes([i]) for i in range(256)}
    for idx, a, b in new_ids:
        byte_table[idx] = byte_table[a] + byte_table[b]

    def encode(raw):
        seq = list(raw)
        for idx, a, b in new_ids:
            out = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i:i+2] == [a, b]:
                    out.append(idx)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        eq(b"".join(byte_table[i] for i in seq), raw, "token byte roundtrip")
        return seq

    stats = {}
    ids = {}
    groups = {}
    for split in ("train", "val", "test"):
        # Test only metadata, IDs, group overlap and raw contract hashes.
        docs = [parse(line) for line in (ROOT / f"data/ch02/prepared/{split}.jsonl").
                read_bytes().splitlines() if line]
        ids[split] = {d["id"] for d in docs}
        groups[split] = {d["group_id"] for d in docs}
        eq(len(ids[split]), len(docs), "unique document IDs")
        eq(len(docs), contract["counts"][split], "document count")
        eq(len(docs), frozen["split_document_counts"][split], "reported count")
        eq(sha(canonical(sorted(ids[split]))), frozen["split_id_sha256"][split], "split ID hash")
        if split == "test":
            continue
        total_bytes = total_targets = 0
        language_counts = Counter()
        fingerprint = hashlib.sha256()
        fingerprint.update((split + "\n").encode())
        chunk = report["config"]["batching"]["chunk_length"]
        for doc in sorted(docs, key=lambda d: d["id"]):
            raw = doc["text"].encode("utf-8")
            seq = encode(raw)
            total_bytes += len(raw)
            n = len(seq) + 1
            total_targets += n
            language_counts[doc["language"]] += n
            x, y = [257] + seq, seq + [258]
            for start in range(0, n, chunk):
                payload = [doc["id"], start, n, x[start:start+chunk], y[start:start+chunk], doc["language"]]
                fingerprint.update(json.dumps(payload, ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8"))
                fingerprint.update(b"\n")
            fingerprint.update(hashlib.sha256(raw).digest())
        stats[split] = {"documents": len(docs), "utf8_bytes": total_bytes,
                        "target_count": total_targets, "content_target_count": total_targets-len(docs),
                        "language_target_counts": dict(language_counts),
                        "fingerprint": fingerprint.hexdigest()}
    for a, b in (("train","val"), ("train","test"), ("val","test")):
        require(not (ids[a] & ids[b] or groups[a] & groups[b]), "split leakage")
    eq(frozen["document_and_group_ids_disjoint"], True, "disjoint report")
    eq(frozen["test_model_evaluations"], 0, "test model evaluations")
    eq(frozen["test_tokens_encoded"], 0, "test tokens encoded")
    eq(stats["train"]["target_count"], 11522, "train target budget")
    eq(stats["val"]["target_count"], 1452, "val target budget")
    eq(frozen["train_targets_per_epoch"], 11522, "train report budget")
    eq(frozen["val_targets_per_pass"], 1452, "val report budget")
    return stats


def loss(metrics, label):
    n = metrics["target_count"]
    require(type(n) is int and n > 0 and metrics["sum_nll"] >= 0, f"{label} count/sum")
    close(metrics["mean_nll"], metrics["sum_nll"] / n, f"{label} NLL")
    close(metrics["perplexity"], math.exp(metrics["sum_nll"] / n), f"{label} PPL")


def evaluation(split, values, budget):
    eq(values["split"], split, "fixed split")
    eq(values["target_count"], budget["target_count"], "fixed target budget")
    eq(values["fingerprint"], budget["fingerprint"], "fixed data fingerprint")
    loss(values, split)
    langs = values["by_language"]
    eq({key: v["target_count"] for key, v in langs.items()},
       budget["language_target_counts"], "language counts")
    for key, metrics in langs.items():
        loss(metrics, key)
    close(math.fsum(v["sum_nll"] for v in langs.values()), values["sum_nll"], "language sum")
    content = values["content_bpb"]
    eq(content["utf8_bytes"], budget["utf8_bytes"], "BPB UTF-8 denominator")
    eq(content["content_target_count"], budget["content_target_count"], "EOS excluded")
    require(0 <= content["sum_nll"] <= values["sum_nll"], "content NLL out of range")
    close(content["bits_per_byte"], content["sum_nll"]/(math.log(2)*budget["utf8_bytes"]), "BPB identity")


def schedule_lr(schedule, step):
    peak, floor = schedule["peak_lr"], schedule["min_lr"]
    warm, count = schedule["warmup_steps"], schedule["total_steps"]
    if step < warm:
        return peak * step/warm
    phase = (step-max(1, warm))/(count-max(1,warm))
    return floor+(peak-floor)*(1+math.cos(math.pi*phase))/2


def same_summary(values, independent):
    eq(set(values), set(independent), "window summary fields")
    for key, v in independent.items():
        if type(v) is float:
            close(values[key], v, key)
        else:
            eq(values[key], v, key)


def summarize(rows, limit):
    success = [r for r in rows if not r["skipped"]]
    skipped = [r for r in rows if r["skipped"]]
    measured = [r for r in rows if r["sum_nll"] is not None]
    nonfinite = sum("nonfinite" in r["skip_reason"].lower() for r in skipped)
    for r in rows:
        require(r["micro_batches"] > 0 and
                0 <= r["processed_micro_batches"] <= r["micro_batches"], "microbatch counts")
        if r["sum_nll"] is not None:
            eq(r["processed_micro_batches"], r["micro_batches"], "complete NLL")
            close(r["mean_nll"], r["sum_nll"]/r["target_count"], "window mean")
        else:
            require(r["skipped"] and r["mean_nll"] is None, "incomplete loss accounting")
        if r["skipped"]:
            require(r["update"] is None and r["skip_reason"], "skip fields")
        else:
            require(r["skip_reason"] is None and r["sum_nll"] is not None and
                    0 <= r["clipped_grad_norm"] <= limit*(1+1e-6), "successful window fields")
            if r["grad_norm"] > limit:
                require(math.isclose(r["clipped_grad_norm"],limit,rel_tol=1e-6), "post-clip norm")
            else:
                close(r["clipped_grad_norm"], r["grad_norm"], "unchanged norm")
    counts = lambda lines: sum(r["target_count"] for r in lines)
    targets = counts(success)
    total = math.fsum(r["sum_nll"] for r in success)
    mean = total / targets if targets else None
    norms = [r["grad_norm"] for r in success]
    clip_count = sum(n > limit for n in norms)
    return {
        "attempted_windows": len(rows), "successful_updates": len(success), "skipped_windows": len(skipped),
        "target_count": counts(rows), "updated_target_count": targets,
        "skipped_target_count": counts(skipped), "sum_nll": total, "mean_nll": mean,
        "perplexity": None if mean is None else math.exp(mean),
        "micro_batches": sum(r["micro_batches"] for r in rows),
        "processed_micro_batches": sum(r["processed_micro_batches"] for r in rows),
        "observed_nll_windows": len(measured), "observed_target_count": counts(measured),
        "nonfinite_skips": nonfinite, "skip_reasons": dict(Counter(r["skip_reason"] for r in skipped)),
        "clipped_windows": clip_count, "clip_rate": clip_count/len(success) if success else None,
        "grad_norm_mean": math.fsum(norms)/len(norms) if norms else None,
        "grad_norm_min": min(norms) if norms else None, "grad_norm_max": max(norms) if norms else None,
        "grad_norm_first": norms[0] if norms else None, "grad_norm_last": norms[-1] if norms else None,
        "first_attempt": rows[0]["attempt"], "last_attempt": rows[-1]["attempt"],
        "first_update": success[0]["update"] if success else None,
        "last_update": success[-1]["update"] if success else None,
    }


def compare_epoch_csv(row, obs):
    eq(row["epoch"], obs["epoch"], "epoch index")
    for split in ("train", "val"):
        e = obs[split]
        eq(row[f"{split}_targets"], e["target_count"], "CSV targets")
        close(row[f"{split}_sum_nll"], e["sum_nll"], "CSV sum")
        close(row[f"{split}_nll"], e["mean_nll"], "CSV NLL")
        close(row[f"{split}_ppl"], e["perplexity"], "CSV PPL")
        close(row[f"{split}_content_bpb"], e["content_bpb"]["bits_per_byte"], "CSV BPB")
    close(row["val_minus_train_nll"], obs["val"]["mean_nll"] - obs["train"]["mean_nll"],
          "CSV generalization gap")
    metrics = obs["windows"]
    aliases = {
        "online_nll": "mean_nll", "online_targets": "updated_target_count",
        "attempted_windows": "attempted_windows", "successful_updates": "successful_updates",
        "skipped_windows": "skipped_windows", "updated_targets": "updated_target_count",
        "clipped_windows": "clipped_windows", "grad_norm_mean": "grad_norm_mean",
        "grad_norm_max": "grad_norm_max",
    }
    for key, source in aliases.items():
        expected = None if metrics is None else metrics[source]
        if type(expected) is float:
            close(row[key], expected, f"CSV {key}")
        else:
            eq(row[key], expected, f"CSV {key}")


def audit_runs(report, history, epochs, budgets):
    expect_runs = {(s, a) for s in report["config"]["seeds"] for a in ("lr_low","lr_high")}
    eq(len(report["runs"]), 4, "number of runs")
    eq(len(history), 160, "number of window rows")
    eq(len(epochs), 24, "number of epoch rows")
    eq(report["history"]["rows"], 160, "report window count")
    eq(report["epochs_csv"]["rows"], 24, "report epoch count")
    key_of = lambda row: (row["seed"], row["arm"])
    eq({key_of(r) for r in report["runs"]}, expect_runs, "run grid")
    eq({key_of(r) for r in history}, expect_runs, "window grid")
    eq({key_of(r) for r in epochs}, expect_runs, "epoch grid")
    eq(report["data_plan"]["windows_per_epoch"], [8]*5, "data window plan")
    eq(report["data_plan"]["planned_targets_per_run"], 11522*5, "data target plan")
    eq(report["data_plan"]["planned_windows_per_run"], 40, "data planned windows")
    fingerprints = {}
    result = []
    for run in report["runs"]:
        key = key_of(run)
        rows = [r for r in history if key_of(r) == key]
        ep_rows = [r for r in epochs if key_of(r) == key]
        obs = run["observations"]
        eq(len(rows),40,"windows per run")
        eq(len(ep_rows),6,"epoch rows per run")
        eq([o["epoch"] for o in obs],list(range(6)),"epoch observations")
        eq([r["epoch"] for r in ep_rows],list(range(6)),"epoch CSV order")
        eq(run["parameter_count"],147776,"parameter count")
        eq(run["binding"]["order_sha256"],report["data_plan"]["order_sha256"],"run data order")
        eq(run["binding"]["windows_per_epoch"],[8]*5,"run binding budget")
        eq(run["binding"]["data_sha256"],report["frozen_data"]["contract_sha256"],"run binding data")
        eq(run["binding"]["run_sha256"], sha(canonical({
            "config_sha256":report["config_sha256"],"seed":key[0],"arm":key[1],
            "lr":report["config"]["arms"][key[1]]})), "run binding hash")
        eq(run["schedule"], {"total_steps":40,"warmup_steps":report["config"]["optimizer"]["warmup_steps"],
                             **report["config"]["arms"][key[1]]}, "schedule settings")
        success_count = 0
        micro_counts = []
        for i, row in enumerate(rows, 1):
            eq(row["attempt"], i, "attempt clock")
            eq(row["epoch"], (i-1)//8+1, "epoch index from window")
            eq(row["window"], (i-1)%8+1, "window index")
            micro = tuple(map(int,row["micro_target_counts"].split(";")))
            require(all(x > 0 for x in micro), "micro target count")
            eq(sum(micro),row["target_count"],"window target sum")
            eq(len(micro),row["micro_batches"],"window micro count")
            eq(row["tail"],len(micro)<report["config"]["accumulation_steps"],"tail window flag")
            micro_counts.append(micro)
            close(row["lr"], schedule_lr(run["schedule"],success_count+1), "LR success-based clock")
            if not row["skipped"]:
                success_count += 1
                eq(row["update"],success_count,"successful update clock")
            else:
                eq(row["update"],None,"skipped update index")
        fingerprints[key] = micro_counts
        updated, skipped, clipped = 0, 0, 0
        for i, (observation, ep_row) in enumerate(zip(obs, ep_rows)):
            for split in ("train","val"):
                evaluation(split,observation[split],budgets[split])
            if i == 0:
                eq(observation["windows"],None,"epoch zero windows")
            else:
                group = [r for r in rows if r["epoch"] == i]
                window_sum = summarize(group,report["config"]["max_grad_norm"])
                eq(window_sum["target_count"],11522,"epoch window target budget")
                same_summary(observation["windows"],window_sum)
                plan = report["data_plan"]["epochs"][i-1]
                eq(plan["targets"],11522,"plan epoch target count")
                eq(plan["micro_batches"],window_sum["micro_batches"],"plan microbatch count")
                eq(plan["tail_micro_batches"],group[-1]["micro_batches"],"plan tail micro count")
                eq(plan["tail_targets"],group[-1]["target_count"],"plan tail target count")
                updated += window_sum["updated_target_count"]
                skipped += window_sum["skipped_windows"]
                clipped += window_sum["clipped_windows"]
            compare_epoch_csv(ep_row, observation)
        eq(run["attempted_windows"],40,"run attempts")
        eq(run["successful_updates"],success_count,"run updates")
        eq(run["skipped_windows"],skipped,"run skips")
        eq(run["attempted_targets"],11522*5,"run attempted targets")
        eq(run["updated_targets"],updated,"run updated targets")
        eq(run["skipped_targets"],11522*5-updated,"run skipped targets")
        eq(run["approximate_training_flops_6PD"],6*147776*updated,"6PD estimate")
        eq(run["final_cursor"],{"epoch":5,"next_window":0},"terminal cursor")
        best = min(obs,key=lambda e: (e["val"]["mean_nll"],e["epoch"]))
        eq(run["diagnosis"]["best_epoch"],best["epoch"],"earliest minimum val epoch")
        close(run["diagnosis"]["best_val_nll"],best["val"]["mean_nll"],"best val NLL")
        result.append({"seed":key[0],"arm":key[1],"attempted_windows":40,
                       "successful_updates":success_count,"skipped_windows":skipped,
                       "clipped_windows":clipped,"updated_targets":updated,
                       "approximate_training_flops_6PD":6*147776*updated})
    require(all(x == next(iter(fingerprints.values())) for x in fingerprints.values()),
            "micro target plan differs by run")
    for seed in report["config"]["seeds"]:
        low, high = [next(r for r in report["runs"] if key_of(r)==(seed,a)) for a in ("lr_low","lr_high")]
        eq(low["initial_model_sha256"],high["initial_model_sha256"],"paired initial model hash")
        eq(low["observations"][0],high["observations"][0],"paired baseline metrics")
        pairs = [p for p in report["paired_comparisons"] if p["seed"] == seed]
        eq(len(pairs),1,"paired result")
        eq(pairs[0]["initialization_equal"],True,"paired initialization flag")
        eq(pairs[0]["attempt_budget_equal"],True,"paired budget flag")
        for split in ("train","val"):
            close(pairs[0][f"final_{split}_nll_high_minus_low"],
                  high["observations"][-1][split]["mean_nll"]-low["observations"][-1][split]["mean_nll"],
                  "paired comparator")
    eq(len({r["initial_model_sha256"] for r in report["runs"]}),2,"distinct seed hashes")
    return result


def audit_checkpoint(path, report):
    dtypes = {"float32": ("f",4), "float64": ("d",8), "uint8": ("B",1), "int64": ("q",8)}
    tensors = {}
    expected_members = {"manifest.json","metadata.json"}
    with zipfile.ZipFile(path) as z:
        eq(z.testzip(),None,"ZIP CRC")
        names = z.namelist()
        eq(len(names),len(set(names)),"duplicate ZIP member")
        require(all(x.compress_type == zipfile.ZIP_STORED for x in z.infolist()),"ZIP compression")
        manifest = parse(z.read("manifest.json"))
        eq(manifest["format"],"arabic_llm.training_checkpoint","checkpoint manifest format")
        eq(manifest["version"],1,"checkpoint manifest version")
        eq(manifest["byte_order"],"little","checkpoint endianness")
        raw_meta = z.read("metadata.json")
        md = parse(raw_meta)
        eq(len(raw_meta),manifest["metadata"]["nbytes"],"metadata size")
        eq(sha(raw_meta),manifest["metadata"]["sha256"],"metadata digest")
        for i, desc in enumerate(manifest["tensors"]):
            name, member, dtype = desc["name"], desc["member"], desc["dtype"]
            eq(member,f"tensor-{i:06d}.bin","tensor member naming")
            require(member not in expected_members and name not in tensors,"duplicate tensor")
            expected_members.add(member)
            code, stride = dtypes[dtype]
            n = math.prod(desc["shape"])
            payload = z.read(member)
            eq(len(payload),desc["nbytes"],"tensor declared size")
            eq(len(payload),n*stride,"tensor numeric size")
            eq(sha(payload),desc["sha256"],"tensor digest")
            lo = hi = None
            if dtype.startswith("float"):
                for (v,) in struct.iter_unpack("<"+code,payload):
                    require(math.isfinite(v),f"nonfinite tensor: {name}")
                    lo = v if lo is None else min(lo,v)
                    hi = v if hi is None else max(hi,v)
            tensors[name] = {**desc,"elements":n,"min":lo,"max":hi}
        eq(set(names),expected_members,"ZIP member set")
        eq(list(tensors),sorted(tensors),"canonical tensor ordering")
    eq(md["format"],"arabic_llm.training_checkpoint.ch21.v1","checkpoint metadata format")
    weights = {k[6:]:v for k,v in tensors.items() if k.startswith("model/")}
    moment1 = {k[8:]:v for k,v in tensors.items() if k.startswith("moment1/")}
    moment2 = {k[8:]:v for k,v in tensors.items() if k.startswith("moment2/")}
    eq(len(weights),20,"unique model tensors")
    eq(sum(v["elements"] for v in weights.values()),147776,"model parameters from raw shapes")
    eq(weights["token_embedding.weight"]["shape"],[768,64],"token embedding shape")
    require("lm_head_weight" not in weights,"weight tying must not duplicate LM head")
    eq(set(weights),set(moment1),"moment1 parameter names")
    eq(set(weights),set(moment2),"moment2 parameter names")
    for k,w in weights.items():
        eq(w["dtype"],"float32","model dtype")
        for m in (moment1[k],moment2[k]):
            eq(m["shape"],w["shape"],"moments shape")
            eq(m["dtype"],w["dtype"],"moments dtype")
        require(moment2[k]["min"] >= 0, "nonnegative second moment")
    rng = tensors["rng/torch_cpu"]
    eq(rng["dtype"],"uint8","RNG state dtype")
    require(rng["nbytes"] > 0,"nonempty RNG state")
    eq(len(tensors),61,"tensor count including RNG")
    state, cursor = md["engine"], md["cursor"]
    eq(cursor,{"epoch":5,"next_window":0},"raw checkpoint terminal cursor")
    eq(state["attempted_windows"],40,"raw checkpoint attempt count")
    rep = report["config"]["representative"]
    run = next(r for r in report["runs"] if (r["seed"],r["arm"]) == (rep["seed"],rep["arm"]))
    eq(state["completed_updates"], run["successful_updates"], "raw checkpoint update count")
    eq(md["binding"],run["binding"],"raw checkpoint binding")
    eq(md["binding"],report["checkpoint"]["binding"],"declared checkpoint binding")
    eq(state["schedule"],run["schedule"],"raw checkpoint schedule")
    eq(md["optimizer"]["steps"],{k:state["completed_updates"] for k in weights},
       "raw optimizer steps")
    raw_model_sha = sha(canonical({k:{"shape":v["shape"],"dtype":"torch."+v["dtype"],
                                      "sha256":v["sha256"]} for k,v in weights.items()}))
    eq(raw_model_sha,run["final_model_sha256"],"raw weight model digest")
    eq(raw_model_sha,report["checkpoint"]["model_sha256"],"declared model digest")
    eq(report["checkpoint"]["successful_updates"],state["completed_updates"],"checkpoint updates")
    eq(report["checkpoint"]["cursor"],cursor,"checkpoint cursor")
    eq(report["checkpoint"]["restored_weights_and_generation_exact"],True,"restored report flag")
    return {"zip_members":len(names),"tensor_count":len(tensors),"model_tensors":len(weights),
            "model_parameters":sum(v["elements"] for v in weights.values()),
            "moment1_tensors":len(moment1),"moment2_tensors":len(moment2),
            "rng_bytes":rng["nbytes"],"metadata_sha256":sha(raw_meta),"model_sha256":raw_model_sha,
            "tensor_payload_bytes":sum(v["nbytes"] for v in tensors.values()),
            "cursor":cursor,"completed_updates":state["completed_updates"]}


def audit_fault(path):
    probe = load(path)
    f = probe["fault"]
    eq(probe["status"],"PASS","fault report status")
    eq(f["status"],"PASS","fault stage status")
    rows = [f["warmup"], f["skipped"], f["recovered"]]
    eq([r["attempt"] for r in rows],[1,2,3],"fault attempt sequence")
    eq([r["update"] for r in rows],[1,None,2],"fault optimizer sequence")
    eq([r["skipped"] for r in rows],[False,True,False],"fault skip sequence")
    eq(f["attempted_windows"],3,"fault attempted windows")
    eq(f["completed_updates"],2,"fault completed updates")
    eq(rows[1]["lr"],rows[2]["lr"],"fault retry LR")
    eq(rows[1]["target_count"],rows[2]["target_count"],"same retry targets")
    eq(rows[1]["sum_nll"],rows[2]["sum_nll"],"same forward loss")
    eq(rows[0]["scale_after"],rows[1]["scale_before"],"scaling continuity")
    eq(rows[1]["scale_after"],rows[1]["scale_before"]/2,"scaling backoff")
    eq(rows[1]["scale_after"],rows[2]["scale_before"],"retry scale")
    eq(f["state_sha256_before_skip"],f["state_sha256_after_skip"],"unchanged state digest")
    for flag in ("grads_cleared","weights_moments_lr_unchanged_on_skip","recovered_vs_unscaled_exact_state_match"):
        eq(f[flag],True,flag)
    eq(f["recovered_vs_unscaled_parameter_delta"],{"l2":0.0,"max_abs":0.0},"recovered exact state")
    summary = summarize(rows,.5)
    same_summary(probe["diagnostics"],summary)
    eq(summary["nonfinite_skips"],1,"fault nonfinite count")
    return {"attempted_windows":3,"successful_updates":2,"nonfinite_skips":1,
            "unchanged_state_sha256":f["state_sha256_before_skip"],
            "recorded_recovery_delta":f["recovered_vs_unscaled_parameter_delta"]}


def audit(directory):
    report_path = directory / "ch22_report.json"
    report = load(report_path)
    eq(report["status"],"PASS","experiment status")
    eq(report["chapter"],22,"chapter")
    config = ROOT/"configs/tensor/ch22.json"
    eq(sha(config.read_bytes()),report["config_sha256"],"experiment config hash")
    eq(load(config),report["config"],"experiment config body")
    profile = ROOT/report["config"]["profile"]
    eq(sha(profile.read_bytes()),report["profile_sha256"],"model profile hash")
    eq(load(profile),report["model"],"model profile body")
    file_fields = {
        "ch22_history.csv":"history","ch22_epochs.csv":"epochs_csv",
        "ch22_pretrained.ckpt":"checkpoint","ch22_generations.json":"generations",
    }
    for name, field in file_fields.items():
        verify_meta(directory/name,report[field])
    files = [meta(report_path), *(meta(directory/name) for name in file_fields),
             meta(directory/"ch22_fault_probe.json")]
    budgets = split_stats(report)
    runs = audit_runs(report,csv_rows(directory/"ch22_history.csv"),
                      csv_rows(directory/"ch22_epochs.csv"),budgets)
    checkpoint = audit_checkpoint(directory/"ch22_pretrained.ckpt", report)
    fault = audit_fault(directory/"ch22_fault_probe.json")
    generation = load(directory/"ch22_generations.json")
    eq(generation["live_and_loaded_exact"],True,"generation equality flag")
    eq({"seed":generation["seed"],"arm":generation["arm"]},report["config"]["representative"],
       "predeclared generation run")
    eq(len(generation["before"]),4,"generation baseline records")
    eq(len(generation["after_loaded_checkpoint"]),4,"generation checkpoint records")
    return {
        "status":"PASS","chapter":22,"reader":"Python standard library only",
        "files":files,"window_rows":160,"epoch_rows":24,"fixed_evaluations":48,
        "token_budgets_recomputed":budgets,"runs":runs,"checkpoint":checkpoint,
        "fault_evidence":fault,"paired_initialization_verified":True,
        "test_model_evaluations_reported":0,"test_tokens_encoded_by_auditor":0,
        "scope":["Recomputes arithmetic, token/UTF-8 budgets and split fingerprints independently.",
                 "Verifies raw checkpoint member hashes, byte sizes, finite values and final model digest.",
                 "Fault atomicity and generation equivalence are checked against recorded evidence; not rerun here.",
                 "No model training, inference, or test text tokenization in this audit."],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    ap.add_argument("--output",type=Path)
    args = ap.parse_args()
    result = audit(args.artifacts)
    target = args.output or args.artifacts/"ch22_independent_audit.json"
    target.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS independent audit —",result["window_rows"],"windows;",
          result["epoch_rows"],"epoch rows;",result["fixed_evaluations"],"fixed evaluations;",
          result["checkpoint"]["model_parameters"],"raw model parameters")
    print("SHA-256",sha(target.read_bytes()))


if __name__ == "__main__":
    main()
