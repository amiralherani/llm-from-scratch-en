"""CH25 independent stdlib audit; does not run PyTorch or encode test text.

Rebuild CH24 training/validation framing, targets and shuffled SFT windows,
cross-check reported arithmetic, selection, raw weight lineage and generation
transcripts, and verify JSON/CSV/ZIP evidence. This is not a forward oracle.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import struct
import zipfile

from audit_ch22 import ROOT, canonical, close, load, meta, parse, require, sha, verify_meta
from audit_ch23 import audit_checkpoint, expected_shapes, independent_bpe
from audit_ch24 import audit_template, make_frames, read_jsonl, validate_data

PAD, BOS, EOS, IGNORE, VOCAB, CONTEXT = 256, 257, 258, -100, 768, 128
CONFIG = ROOT / "configs/training/ch25.json"


def eq(actual, expected, name):
    identical = actual == expected if isinstance(expected, set) else canonical(actual) == canonical(expected)
    require(identical, f"{name}: expected {expected!r}, got {actual!r}")


def audit_sources(cfg):
    eq(cfg["chapter"], 25, "chapter")
    eq(cfg["format"], "arabic_llm.ch25_sft", "config format")
    eq(cfg["version"], 1, "config version")
    eq(cfg["epochs"], 16, "fixed epochs")
    eq(cfg["batching"], {"accumulation_steps": 2, "batch_size": 4,
                          "context_length": CONTEXT}, "batching")
    eq(cfg["budget"], {"micro_batches_per_epoch": 7, "total_attempted_windows": 64,
                        "total_train_targets": 2464, "train_records": 28,
                        "train_targets_per_epoch": 154, "windows_per_epoch": 4},
       "training budget")
    eq(cfg["selection"], {"direction": "min", "early_stopping": False,
                          "eligible_epochs": "1..16", "metric": "val_mean_nll",
                          "ties": "earliest"}, "selection protocol")
    eq(cfg["optimizer"]["fresh_state"], True, "new optimizer")
    eq(cfg["backend"], "sdpa_math", "CPU backend")
    eq(cfg["precision"], "fp32", "precision")
    eq(cfg["device"], "cpu", "device")
    eq(cfg["threads"], 1, "threads")
    refs = cfg["references"]
    expected = {
        "base_checkpoint": "artifacts/ch23_pretrained.ckpt",
        "base_training_report": "artifacts/ch23_train_report.json",
        "ch24_config": "configs/data/ch24.json",
        "ch24_report": "artifacts/ch24_report.json",
        "ch24_train_encodings": "artifacts/ch24_train_encodings.jsonl",
        "ch24_val_encodings": "artifacts/ch24_val_encodings.jsonl",
        "dataset_manifest": "data/ch24/manifest.json",
        "template": "artifacts/ch24_chat_template.json",
        "tokenizer": "artifacts/tokenizer_ch02.json",
    }
    eq(set(refs), set(expected), "frozen reference inventory")
    for name, path in expected.items():
        eq(refs[name]["path"], path, f"{name} path")
        eq(sha((ROOT / path).read_bytes()), refs[name]["sha256"], f"{name} hash")
    base_report = load(ROOT / expected["base_training_report"])
    base_path = ROOT / expected["base_checkpoint"]
    verify_meta(base_path, base_report["checkpoint"])
    base = audit_checkpoint(base_path, base_report)
    model_config = base_report["checkpoint"]["binding"]["config"]
    eq(model_config, load(ROOT / "configs/model/tiny_frozen.json"), "base model config")
    eq(model_config["tokenizer_sha256"], refs["tokenizer"]["sha256"], "base tokenizer digest")
    ch24_config = load(ROOT / expected["ch24_config"])
    ch24_report = load(ROOT / expected["ch24_report"])
    # validate_data checks all split raw digests, metadata and split leakage.
    # It never invokes BPE; only train/val are framed below.
    records, manifest_summary = validate_data(ch24_config, ch24_report)
    encode = independent_bpe()
    audit_template(ROOT / "artifacts", ch24_report, ch24_config, encode)
    rebuilt = {}
    stats = {}
    for split in ("train", "val"):
        rows = []
        for record in records[split]:
            ids, spans, roles, kinds = make_frames(record["messages"], encode)
            prompt, pspans, _, _ = make_frames(record["messages"][:-1], encode, True)
            y = ids[1:]
            mask = [r == "assistant" and k in ("content", "eos")
                    for r, k in zip(roles[1:], kinds[1:])]
            labels = [token if keep else IGNORE for token, keep in zip(y, mask)]
            require(any(mask), "nonempty candidate target set")
            # Explicitly verify first answer token and assistant EOS target alignment.
            for span in spans:
                if span["role"] == "assistant" and span["kind"] in ("content", "eos"):
                    i = span["start"]
                    eq(labels[i-1], ids[i], "first assistant token/EOS target")
            rows.append({
                "id": record["id"], "group_id": record["group_id"],
                "language": record["language"], "ids": ids, "spans": spans,
                "prompt_ids": prompt, "prompt_spans": pspans,
                "assistant_candidate_mask": mask,
                "targets": len(ids) - 1, "assistant_candidate_targets": sum(mask),
            })
        want = ROOT / expected[f"ch24_{split}_encodings"]
        eq(rows, read_jsonl(want), f"{split} independent encoding and shifted mask")
        require(want.read_bytes() == b"".join(canonical(r) + b"\n" for r in rows),
                "encoding artifact canonical bytes")
        rebuilt[split] = rows
        stats[split] = {
            "examples": len(rows),
            "target_count": sum(r["assistant_candidate_targets"] for r in rows),
            "valid_target_count": sum(r["targets"] for r in rows),
            "assistant_eos_count": sum(s["role"] == "assistant" and s["kind"] == "eos"
                                       for r in rows for s in r["spans"]),
        }
    eq(stats["train"]["target_count"], 154, "train assistant targets")
    eq(stats["val"]["target_count"], 44, "val assistant targets")
    return base, model_config, ch24_report["dataset_fingerprint"], manifest_summary, rebuilt, stats


def epoch_plan(cfg, rows, epoch):
    order = list(rows)
    random.Random(cfg["data_order_seed"] + epoch).shuffle(order)
    batch_size = cfg["batching"]["batch_size"]
    accum = cfg["batching"]["accumulation_steps"]
    micros = [order[i:i+batch_size] for i in range(0, len(order), batch_size)]
    windows = [micros[i:i+accum] for i in range(0, len(micros), accum)]
    return [
        {"record_ids": [r["id"] for b in win for r in b],
         "micro_batch_targets": [sum(r["assistant_candidate_targets"] for r in b) for b in win],
         "micro_batches": len(win),
         "target_count": sum(r["assistant_candidate_targets"] for b in win for r in b),
         "valid_target_count": sum(r["targets"] for b in win for r in b)}
        for win in windows
    ]


def audit_metric(m, stats, expected_batches):
    for name in ("examples", "target_count", "valid_target_count"):
        eq(m[name], stats[name], f"SFT metric {name}")
    eq(m["batches"], expected_batches, "fixed-order evaluation batch count")
    require(type(m["sum_nll"]) in (int, float) and m["sum_nll"] >= 0,
            "valid nonnegative SFT total")
    expected = m["sum_nll"] / m["target_count"]
    close(m["mean_nll"], expected, "assistant-target weighted NLL")
    close(m["ppl"], math.exp(expected), "assistant perplexity")
    return expected


def lr_at(cfg, update):
    peak, floor = cfg["lr"]["peak_lr"], cfg["lr"]["min_lr"]
    warm, total = cfg["optimizer"]["warmup_steps"], cfg["budget"]["total_attempted_windows"]
    if update < warm:
        return peak * update / warm
    if update == warm:
        return peak
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (update-warm)/(total-warm)))


def raw_sft_checkpoint(path, expected_binding):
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
        eq(metadata["format"], "arabic_llm.sft_weights", "SFT metadata format")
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


def decode_generated(ids):
    tok = load(ROOT / "artifacts/tokenizer_ch02.json")
    table = {i: bytes((i,)) for i in range(256)}
    for i, (a, b) in enumerate(tok["merges"], 259):
        table[i] = table[a] + table[b]
    raw = b"".join(table[i] for i in ids if i != EOS)
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


def audit_generation_result(row, expected_prompt, max_new):
    eq(row["prompt_ids"], expected_prompt, "prompt framing independent from training answers")
    gen = row["generated_ids"]
    require(type(gen) is list and len(gen) <= max_new, "generation budget")
    require(all(type(i) is int and 0 <= i < VOCAB and i not in (PAD, BOS) for i in gen),
            "generated ID contract")
    eq(row["ids"], expected_prompt + gen, "unmodified output IDs")
    n = len(row["ids"])
    require(n <= CONTEXT, "generation context budget")
    if EOS in gen:
        eq(gen[-1], EOS, "EOS terminates generated suffix")
        eq(gen.count(EOS), 1, "one terminal generated EOS")
        reason = "eos"
    elif n == CONTEXT:
        reason = "context_limit"
    else:
        eq(len(gen), max_new, "generation reaches token limit")
        reason = "max_new_tokens"
    eq(row["stop_reason"], reason, "stop reason")
    text, valid = decode_generated(gen)
    eq(row["text"], text, "generated UTF-8 text")
    eq(row["utf8_valid"], valid, "UTF-8 indicator")


def expected_plan(cfg, rows):
    plan = []
    for epoch in range(1, cfg["epochs"] + 1):
        windows = []
        for i, w in enumerate(epoch_plan(cfg, rows, epoch), 1):
            b = cfg["batching"]["batch_size"]
            ids = w["record_ids"]
            windows.append({"window": i,
                "microbatch_record_ids": [ids[j:j+b] for j in range(0, len(ids), b)],
                "microbatch_target_counts": w["micro_batch_targets"],
                "target_count": w["target_count"]})
        eq(sum(w["target_count"] for w in windows), 154, "epoch assistant targets")
        eq(len(windows), 4, "epoch windows")
        eq([len(w["microbatch_record_ids"]) for w in windows], [2, 2, 2, 1], "tail window")
        plan.append({"epoch": epoch, "shuffle_seed": cfg["data_order_seed"]+epoch,
                     "windows": windows})
    return plan


def read_csv(path):
    import csv
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                "unique nonempty CSV fields")
        rows = list(reader)
        require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
                "regular CSV records")
    return rows


def audit_training(artifacts, cfg, report, rebuilt, stats):
    plan = expected_plan(cfg, rebuilt["train"])
    eq(report["run"]["data_plan"], plan, "independently rebuilt per-epoch plan")
    eq(report["frozen_data"]["plan_sha256"], sha(canonical(plan)), "plan digest")
    history = read_csv(artifacts / "ch25_history.csv")
    eq(len(history), cfg["budget"]["total_attempted_windows"], "history count")
    observations = report["run"]["observations"]
    eq(len(observations), 17, "observations including baseline")
    eq([r["epoch"] for r in observations], list(range(17)), "observation epochs")
    attempted = succeeded = consumed = updated = 0
    exposures = Counter()
    success_nll = []
    for ep, row in enumerate(observations):
        if ep:
            for spec in plan[ep-1]["windows"]:
                win = history[attempted]
                attempted += 1
                eq(int(win["epoch"]), ep, "window epoch")
                eq(int(win["window"]), spec["window"], "window position")
                eq(parse(win["microbatch_record_ids"]), spec["microbatch_record_ids"], "ordered IDs")
                eq(parse(win["microbatch_target_counts"]), spec["microbatch_target_counts"], "micro targets")
                for ids in spec["microbatch_record_ids"]:
                    exposures.update(ids)
                eq(int(win["micro_batches"]), len(spec["microbatch_record_ids"]), "micro count")
                eq(int(win["target_count"]), spec["target_count"], "assistant targets")
                eq(int(win["attempt"]), attempted, "attempt clock")
                eq(int(win["attempted_windows_after"]), attempted, "attempted clock")
                close(float(win["lr"]), lr_at(cfg, succeeded+1), "LR at candidate update")
                close(float(win["scale_before"]), 1.0, "no scale before")
                close(float(win["scale_after"]), 1.0, "no scale after")
                count = int(win["target_count"])
                consumed += count
                require(win["skipped"] in ("True", "False"), "skip flag")
                if win["skipped"] == "False":
                    succeeded += 1
                    updated += count
                    eq(int(win["update"]), succeeded, "successful update clock")
                    eq(int(win["processed_micro_batches"]), int(win["micro_batches"]), "batch forwards")
                    require(float(win["sum_nll"]) >= 0, "nonnegative NLL")
                    close(float(win["mean_nll"]), float(win["sum_nll"]) / count, "weighted window NLL")
                    success_nll.append(float(win["sum_nll"]))
                    require(0 <= float(win["clipped_grad_norm"]) <= cfg["max_grad_norm"]+1e-6, "clip bound")
                    require(float(win["grad_norm"]) >= float(win["clipped_grad_norm"])-1e-6, "norm not increased")
                    eq(win["skip_reason"], "", "no skip reason")
                else:
                    eq(win["update"], "", "no update when skipped")
                    require(bool(win["skip_reason"]), "numeric skip reason")
                    processed = int(win["processed_micro_batches"])
                    require(0 <= processed <= int(win["micro_batches"]), "processed batches")
                    if processed < int(win["micro_batches"]):
                        eq(win["sum_nll"], "", "partial NLL absent")
                        eq(win["mean_nll"], "", "partial mean absent")
                    else:
                        close(float(win["mean_nll"]), float(win["sum_nll"])/count, "skipped forward NLL")
                eq(int(win["successful_updates_after"]), succeeded, "success clock after window")
        for k, v in (("attempted_windows", attempted), ("successful_updates", succeeded),
                     ("skipped_windows", attempted-succeeded), ("consumed_targets", consumed),
                     ("updated_targets", updated)):
            eq(row[k], v, "observation " + k)
        for split in ("train", "val"):
            batches = math.ceil(stats[split]["examples"] / cfg["batching"]["batch_size"])
            audit_metric(row[split], stats[split], batches)
    eq(dict(exposures), {r["id"]: 16 for r in rebuilt["train"]}, "record exposures")
    eq(consumed, 2464, "total assistant exposures")
    expected_rows = [
        {**{k:v for k,v in o.items() if k not in ("train", "val")},
         **{f"{s}_{k}": v for s in ("train","val") for k, v in o[s].items()}}
        for o in observations]
    eq(read_csv(artifacts / "ch25_epochs.csv"),
       [{k: str(v) if v is not None else "" for k, v in row.items()} for row in expected_rows],
       "epoch CSV/JSON consistency")
    eligible = observations[1:]
    best = min(eligible, key=lambda o: (o["val"]["mean_nll"], o["epoch"]))
    trace = report["run"]["selection_trace"]
    eq(len(trace), 16, "trained candidate trace")
    previous = math.inf
    for candidate, obs in zip(trace, eligible):
        eq(candidate["epoch"], obs["epoch"], "candidate epoch")
        eq(candidate["val_nll"], obs["val"]["mean_nll"], "candidate NLL")
        eq(candidate["selected_at_epoch"], candidate["val_nll"] < previous, "strict earliest improvement")
        for k in ("attempted_windows", "successful_updates"):
            eq(candidate[k], obs[k], "candidate clocks")
        for k in ("candidate_sha256", "model_sha256"):
            require(type(candidate[k]) is str and len(candidate[k]) == 64 and
                    all(c in "0123456789abcdef" for c in candidate[k]), "candidate digest")
        require(type(candidate["candidate_bytes"]) is int and candidate["candidate_bytes"]>0,
                "candidate byte size")
        previous = min(previous, candidate["val_nll"])
    selected = trace[best["epoch"]-1]
    summary = {"attempted_windows": attempted, "successful_updates": succeeded,
               "skipped_windows": attempted-succeeded, "consumed_targets": consumed,
               "updated_targets": updated, "skipped_target_exposures": consumed-updated,
               "successful_window_sum_nll": math.fsum(success_nll),
               "successful_window_mean_nll": math.fsum(success_nll)/updated if updated else None,
               "baseline": observations[0], "selected": best, "final": observations[-1]}
    for k in ("attempted_windows", "successful_updates", "skipped_windows", "consumed_targets",
              "updated_targets"):
        eq(report["run"][k], summary[k], "terminal run " + k)
    eq(report["run"]["terminal_model_sha256"], trace[-1]["model_sha256"], "terminal digest")
    eq(report["run"]["planned_windows"], 64, "planned windows")
    eq(report["run"]["optimizer_final_state_count"], 20 if succeeded else 0, "optimizer state count")
    eq(report["run"]["selected_reload_metrics_exact"], True, "recorded reload metric equality")
    return best, selected, summary


def audit_generations(path, cfg, base_sha, chosen, val_rows):
    report = load(path)
    eq(report["chapter"], 25, "generation chapter")
    eq(report["config"], cfg["generation"], "frozen generation protocol")
    eq(report["base_model_sha256"], base_sha, "base generation lineage")
    eq(report["selected_model_sha256"], chosen["model_sha256"], "selected generation lineage")
    eq(report["selected_epoch"], chosen["epoch"], "generation selected epoch")
    eq(cfg["generation"]["record_ids"], ["ch24-15-ar", "ch24-15-en"], "fixed generation IDs")
    val = {r["id"]: r for r in val_rows}
    raw = {r["id"]: r for r in read_jsonl(ROOT/"data/ch24/val.jsonl")}
    outcomes = {}
    for phase in ("before", "selected"):
        eq([r["id"] for r in report[phase]], cfg["generation"]["record_ids"], "fixed prompt IDs")
        outcomes[phase] = []
        for r in report[phase]:
            ident = r["id"]
            eq(r["split"], "val", "generation split")
            eq(r["language"], val[ident]["language"], "language")
            eq(r["messages"], raw[ident]["messages"][:-1], "prompt messages")
            eq(r["reference_assistant"], raw[ident]["messages"][-1]["content"], "reference text")
            for method in ("greedy", "sampling"):
                result = r[method]
                audit_generation_result(result, val[ident]["prompt_ids"],
                                        cfg["generation"]["max_new_tokens"])
                outcomes[phase].append({"id": ident, "method": method,
                    "generated_tokens": len(result["generated_ids"]), "reason": result["stop_reason"],
                    "utf8_valid": result["utf8_valid"]})
    return outcomes


def audit(artifacts):
    cfg = load(CONFIG)
    config_sha = sha(CONFIG.read_bytes())
    eq(config_sha, "b23c31603a5e33ac75aad198f039c8082abe1542124d6b9b276a10fe085e154b",
       "frozen protocol file SHA")
    base, model, fingerprint, data, rebuilt, stats = audit_sources(cfg)
    report_path = artifacts / "ch25_report.json"
    report = load(report_path)
    eq(report["status"], "PASS", "training report status")
    eq(report["chapter"], 25, "report chapter")
    eq(report["config"], cfg, "report config")
    eq(report["config_sha256"], config_sha, "report configuration digest")
    eq(report["model"], model, "report model geometry")
    eq(report["parameters"], 147776, "parameters")
    eq(report["initial_model_sha256"], base["model_sha256"], "initial base weights")
    eq(report["base"]["model_sha256"], base["model_sha256"], "reported base sha")
    eq(report["base"]["checkpoint_sha256"], cfg["references"]["base_checkpoint"]["sha256"], "base ckpt")
    base_report = load(ROOT / cfg["references"]["base_training_report"]["path"])
    eq(report["base"]["selected_epoch"], base_report["checkpoint"]["selected_epoch"], "base selected epoch")
    eq(report["base"]["discarded_pretraining_optimizer_states"], base["model_tensors"], "old states")
    eq(report["base"]["new_optimizer_initial_state_count"], 0, "fresh optimizer")
    frozen = report["frozen_data"]
    eq(frozen["references"], cfg["references"], "frozen references")
    eq(frozen["dataset_fingerprint"], fingerprint, "dataset lineage")
    manifest = load(ROOT / cfg["references"]["dataset_manifest"]["path"])
    eq(frozen["split_fingerprints"], {k:v["fingerprint"] for k,v in manifest["files"].items()}, "split fingerprints")
    for k, field in (("records", "examples"), ("assistant_targets_per_pass", "target_count"),
                     ("valid_targets_per_pass", "valid_target_count")):
        eq(frozen[k], {s:stats[s][field] for s in ("train", "val")}, "split " + k)
    for k in ("instruction_test_tokens_encoded", "instruction_test_model_evaluations",
              "pretraining_test_tokens_encoded", "pretraining_test_model_evaluations"):
        eq(frozen[k], 0, "recorded no-test scoring/encoding")
    eq(set(report["outputs"]), {"ch25_history.csv", "ch25_epochs.csv", "ch25_generations.json"}, "output inventory")
    for name, desc in report["outputs"].items():
        verify_meta(artifacts/name, desc)
    best, chosen, summary = audit_training(artifacts, cfg, report, rebuilt, stats)
    refs = cfg["references"]
    binding = {"model_config": model, "tokenizer_sha256": refs["tokenizer"]["sha256"],
               "template_sha256": refs["template"]["sha256"],
               "dataset_manifest_sha256": refs["dataset_manifest"]["sha256"],
               "dataset_fingerprint": fingerprint, "base_checkpoint_sha256": refs["base_checkpoint"]["sha256"],
               "sft_config_sha256":config_sha, "selected_epoch":best["epoch"],
               "selected_updates":best["successful_updates"], "selected_val_nll": best["val"]["mean_nll"]}
    ckpt = report["checkpoint"]
    for k, v in (("selected_epoch",best["epoch"]), ("successful_updates",best["successful_updates"]),
                 ("attempted_windows",best["attempted_windows"]), ("val_nll",best["val"]["mean_nll"]),
                 ("model_sha256",chosen["model_sha256"]), ("sha256",chosen["candidate_sha256"]),
                 ("bytes",chosen["candidate_bytes"]), ("binding",binding),
                 ("weights_only",True), ("resumable_training",False)):
        eq(ckpt[k], v, "selected checkpoint " + k)
    checkpoint_path = artifacts / "ch25_sft.ckpt"
    verify_meta(checkpoint_path, ckpt)
    selected_raw = raw_sft_checkpoint(checkpoint_path, binding)
    eq(selected_raw["model_sha256"], chosen["model_sha256"], "selected raw weight digest")
    generations = audit_generations(artifacts/"ch25_generations.json", cfg,
                                    base["model_sha256"], chosen, rebuilt["val"])
    return {"chapter":25, "status":"PASS", "scope":"stdlib audit of data, arithmetic, recorded lineage and raw checkpoint/generation artifacts; no training or inference rerun; no test tokenization",
            "report":meta(report_path), "config_sha256":config_sha,
            "dataset_fingerprint":fingerprint, "data":data, "split_counts":stats,
            "base_raw":base, "training":summary, "selected_checkpoint_raw":selected_raw,
            "generations":generations, "test_tokens_encoded_by_audit":0, "model_forwards_by_audit":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT/"artifacts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.artifacts)
    output = args.output or args.artifacts / "ch25_independent_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False)+"\n", encoding="utf-8")
    s = result["training"]
    print(f"PASS independent CH25 audit: 34 encoded train/val records, {s['attempted_windows']} windows, "
          f"{s['consumed_targets']} assistant exposures, selected epoch {s['selected']['epoch']}, "
          "20 raw weight tensors, 8 generation transcripts; no test tokenization or model forwards")
    print("SHA-256", sha(output.read_bytes()))


if __name__ == "__main__":
    main()
