"""CH28: an independent audit with the standard library: the trace, the reward, the plan and the ratios.

It does not import PyTorch, GRPO or the runner, and does not rerun forward/backward. It rebuilds
BPE, the rewards and the budgets from the raw sources, and checks the weight containers, the content
hash and the recorded update chains. test is for structural/hash checks only, as in CH27.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import struct
import zipfile

from audit_ch22 import ROOT, canonical, load, meta, parse, require, sha, verify_meta
from audit_ch23 import independent_bpe
from audit_ch24 import make_frames, read_jsonl
from audit_ch25 import eq, expected_shapes
from audit_ch27 import audit_data, audit_sources, check_rollouts, independent_answer, oracle, vocab_bytes


CONFIG = ROOT / "configs/training/ch28.json"
CONFIG_SHA = "782ffda7b2b3ea304c15e5e71c1df9a147ced4899b4a99aaae552a03b8c505d3"
FILES = {"ch28_bootstrap.ckpt", "ch28_grpo.ckpt", "ch28_bootstrap_history.jsonl",
         "ch28_control_history.jsonl", "ch28_train_rollouts.jsonl",
         "ch28_grpo_history.jsonl", "ch28_eval_rollouts.jsonl"}
MODELS = ("control_sft", "bootstrap", "grpo")
SPLITS = ("train", "val")
REWARD = {"reward", "reason", "expected", "parsed"}
METRICS = {"attempted_steps", "successful_steps", "active_groups", "total_groups",
           "loss", "policy_loss", "kl", "clip_fraction", "grad_norm", "lr",
           "updated", "skip_reason"}
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def digest_string(v):
    require(type(v) is str and DIGEST.fullmatch(v) is not None, "invalid SHA-256 string")


def number(v, label, *, minimum=None, maximum=None):
    require(type(v) in (int, float) and math.isfinite(v), label + ": finite number")
    if minimum is not None:
        require(v >= minimum, label + ": lower bound")
    if maximum is not None:
        require(v <= maximum, label + ": upper bound")


def close(a, b, label, *, abs_tol=1e-10, rel_tol=1e-10):
    number(a, label)
    require(math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol), label)


def chunks(rows, n):
    return [rows[i:i+n] for i in range(0, len(rows), n)]


def lr_at(cfg, total, step):
    # a successful warmup, then a cosine; the skipped attempt does not use a step.
    w, peak, floor = cfg["warmup_steps"], cfg["peak_lr"], cfg["min_lr"]
    if step < w:
        return peak * step / w
    if step == w:
        return peak
    if step == total:
        return floor
    return floor + (peak-floor)/2 * (1+math.cos(math.pi*(step-w)/(total-w)))


def ch28_seed(root_seed, round_index, rid, i):
    raw = json.dumps(["ch28-rollout", root_seed, round_index, rid, i],
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int(sha(raw)[:16], 16) % (1 << 63)


def ch27_seed(root_seed, rid, i):
    return int(sha(f"{root_seed}|{rid}|{i}".encode("utf-8"))[:16], 16) % (1 << 63)


def raw_reward(row, record, prompt, table, budget, context, *, display):
    # we rebuild the text from the bytes; we do not trust the text field or re-tokenize the answer.
    eq(row["prompt_ids"], prompt, "independent prompt IDs")
    gen = row["generated_ids"]
    require(type(gen) is list and 1 <= len(gen) <= budget and
            all(type(i) is int and (i in table or i == 258) for i in gen),
            "actual generated IDs are legal and budgeted")
    require(258 not in gen[:-1] and len(prompt)+len(gen) <= context,
            "terminal EOS and context")
    complete = gen[-1] == 258
    if complete:
        reason, content = "eos", gen[:-1]
    elif len(prompt)+len(gen) == context:
        reason, content = "context_limit", gen
    else:
        eq(len(gen), budget, "incomplete reaches budget")
        reason, content = "max_new_tokens", gen
    eq(row["stop_reason"], reason, "stop reason")
    raw = b"".join(table[i] for i in content)
    try:
        text = raw.decode("utf-8", errors="strict")
        valid = True
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        valid = False
    if display:
        eq(row["text"], text, "display text")
        eq(row["utf8_valid"], valid, "UTF-8 flag")
    expected = oracle(record["operation"], record["operands"])
    result = independent_answer(text, expected, completed=complete, utf8_valid=valid)
    eq({k:row[k] for k in REWARD}, result, "independent arithmetic reward")
    return len(gen)


def stats(rows, width):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row["reward"])
    require(by_id and all(len(v) == width for v in by_id.values()), "group width")
    sums = [sum(v) for v in by_id.values()]
    return {"groups":len(sums), "samples":len(rows), "correct":sum(sums),
            "mixed_groups":sum(0<n<width for n in sums),
            "all_zero_groups":sums.count(0), "all_one_groups":sums.count(width),
            "reason_counts":dict(sorted(Counter(r["reason"] for r in rows).items()))}


def check_checkpoint(path, report, cfg, model_config, stage, parent, attempts, successes):
    # a safe container without pickle: check the manifest, the payload and the shapes independently.
    binding = {"model_config": model_config, "stage":stage,
               "dataset_fingerprint":cfg["dataset_fingerprint"], "config_sha256":CONFIG_SHA,
               "parent_model_sha256":parent, "reference_model_sha256":parent,
               "successful_updates":successes, "attempted_updates":attempts}
    for key in ("tokenizer", "template", "dataset_manifest", "sft_checkpoint"):
        binding[key+"_sha256"] = cfg["references"][key]["sha256"]
    eq(report["binding"], binding, "reported expected stage binding")
    verify_meta(path, report)
    for k, val in (("weights_only",True), ("resumable_training",False), ("exact_reload",True)):
        eq(report[k], val, "checkpoint recorded " + k)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        eq(len(set(names)), len(names), "unique archive members")
        eq(archive.testzip(), None, "ZIP CRC")
        require(all(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits&1
                    for info in archive.infolist()), "plain raw ZIP")
        manifest = parse(archive.read("manifest.json"))
        eq(manifest["format"], "arabic_llm.training_checkpoint", "container format")
        eq(manifest["version"], 1, "container version")
        eq(manifest["byte_order"], "little", "container byte order")
        md_raw = archive.read("metadata.json")
        eq(manifest["metadata"]["nbytes"], len(md_raw), "metadata byte length")
        eq(manifest["metadata"]["sha256"], sha(md_raw), "metadata payload digest")
        md = parse(md_raw)
        eq(set(md), {"format","version","kind","resumable","binding","architecture","model_sha256"},
           "metadata exact fields")
        eq(md["format"], "arabic_llm.grpo_stage_weights", "stage metadata format")
        eq(md["version"], 1, "stage metadata version")
        eq(md["kind"], "weights_only", "stage metadata kind")
        eq(md["resumable"], False, "no resume metadata")
        eq(md["binding"], binding, "independent stage binding")
        eq(md["architecture"], {"base":10000.0,"eps":1e-5,"backend":"sdpa_math","dtype":"float32"},
           "architecture execution contract")
        shapes = expected_shapes(model_config)
        weights = {}
        for i, desc in enumerate(manifest["tensors"]):
            name, member = desc["name"], desc["member"]
            require(name.startswith("model/"), "weights only, no optimizer/RNG tensors")
            key = name[6:]
            require(key in shapes and key not in weights, "unique exact model key")
            eq(member, f"tensor-{i:06d}.bin", "canonical member name")
            eq(desc["dtype"], "float32", "raw float32")
            eq(desc["shape"], shapes[key], "shape from architecture")
            raw = archive.read(member)
            size = 4 * math.prod(shapes[key])
            eq(len(raw), size, "tensor payload size")
            eq(desc["nbytes"], size, "manifest tensor size")
            eq(desc["sha256"], sha(raw), "raw tensor digest")
            require(all(math.isfinite(v) for v, in struct.iter_unpack("<f", raw)), "finite weights")
            weights[key] = {"dtype":"torch.float32","shape":shapes[key],"sha256":sha(raw)}
        eq(set(weights), set(shapes), "complete model tensors")
        eq(list(weights), sorted(weights), "canonical weight order")
        eq(set(names), {"manifest.json","metadata.json"} |
           {f"tensor-{i:06d}.bin" for i in range(len(weights))}, "no extra payloads")
        count = sum(math.prod(s) for s in shapes.values())
        eq(count, cfg["model"]["parameters"], "parameter count")
        digest = sha(canonical(weights))
        eq(md["model_sha256"], digest, "weight payload fingerprint")
        eq(report["model_sha256"], digest, "reported weight fingerprint")
        if successes == 0:
            eq(digest, parent, "zero-update stage unchanged")
    return {**meta(path), "model_sha256":digest, "binding":binding, "metadata_sha256":sha(md_raw),
            "weight_tensors":len(weights), "model_parameters":count, "resumable":False}


def check_bootstrap(rows, report, cfg, train, prompts):
    b = cfg["bootstrap"]
    encode = independent_bpe()
    target_counts, valid_counts = {}, {}
    for r in train:
        # train only: proof that the number of history targets equals the right answer + EOS.
        answer = str(oracle(r["operation"], r["operands"]))
        ids, _, roles, kinds = make_frames(r["messages"]+[{"role":"assistant","content":answer}], encode)
        eq(ids[:len(prompts[r["id"]])], prompts[r["id"]], "bootstrap prompt prefix")
        count = sum(role=="assistant" and kind in ("content","eos")
                    for role, kind in zip(roles[1:], kinds[1:]))
        target_counts[r["id"]] = count
        valid_counts[r["id"]] = len(ids)-1
    plan = []
    for ep in range(1, b["epochs"]+1):
        order = list(range(len(train)))
        random.Random(b["data_order_seed"]+ep).shuffle(order)
        plan.append(chunks(chunks(order, b["batch_size"]), b["accumulation_steps"]))
    eq(sha(canonical(plan)), report["bootstrap_plan_sha256"], "bootstrap plan digest")
    hist = report["bootstrap"]
    expected_total = sum(map(len, plan))
    eq(expected_total, b["attempted_updates"], "bootstrap configured updates")
    eq(len(rows), expected_total, "bootstrap history length")
    success, attempt, total_targets, updated_targets = 0, 0, 0, 0
    epoch_successes = []
    for ep, windows in enumerate(plan, 1):
        for w, window in enumerate(windows, 1):
            row = rows[attempt]
            attempt += 1
            records = [[train[i]["id"] for i in micro] for micro in window]
            eq([row["epoch"], row["window"], row["attempt"], row["records"]],
               [ep, w, attempt, records], "bootstrap window/order")
            n = sum(target_counts[rid] for micro in records for rid in micro)
            total_targets += n
            eq(row["target_count"], n, "assistant targets per window")
            eq(row["micro_batches"], len(window), "bootstrap microbatch count")
            close(row["lr"], lr_at(b, expected_total, success+1), "bootstrap candidate LR")
            eq([row["scale_before"],row["scale_after"]], [1.0,1.0], "bootstrap FP32 scale")
            if row["skipped"] is True:
                require(type(row["skip_reason"]) is str and row["skip_reason"], "skip reason")
                eq(row["update"], None, "skipped bootstrap update ID")
            else:
                eq(row["skipped"], False, "bootstrap success flag")
                eq(row["skip_reason"], None, "successful reason")
                success += 1
                updated_targets += n
                eq(row["update"], success, "bootstrap success index")
                eq(row["processed_micro_batches"], len(window), "processed microbatches")
                number(row["sum_nll"], "bootstrap total NLL", minimum=0)
                close(row["mean_nll"], row["sum_nll"]/n, "bootstrap mean NLL")
                number(row["grad_norm"], "bootstrap gradient norm", minimum=0)
                number(row["clipped_grad_norm"], "bootstrap clipped norm", minimum=0,
                       maximum=b["max_grad_norm"]+1e-6)
            eq(row["successful_updates_after"], success, "bootstrap cumulative success")
        epoch_successes.append(success)
    eq(hist["attempted_updates"], attempt, "reported bootstrap attempts")
    eq(hist["successful_updates"], success, "reported bootstrap successes")
    eq(hist["skipped_updates"], attempt-success, "reported bootstrap skips")
    eq(hist["targets_consumed"], total_targets, "reported consumed targets")
    eq(hist["targets_updated"], updated_targets, "reported updated targets")
    eq(hist["initial_model_sha256"], cfg["initial_model_sha256"], "bootstrap starts SFT")
    eq(len(hist["epochs"]), b["epochs"], "epoch observations")
    number(hist["optimizer_final_state_count"], "bootstrap optimizer tensors", minimum=1)
    for ep, metric in enumerate([hist["initial_train_sft"]]+hist["epochs"]):
        eq(metric["target_count"], sum(target_counts.values()), "train-only eval target count")
        eq(metric["valid_target_count"], sum(valid_counts.values()), "train-only valid target count")
        eq(metric["examples"], len(train), "train-only observation examples")
        eq(metric["batches"], math.ceil(len(train)/b["batch_size"]), "train-only observation batches")
        close(metric["mean_nll"], metric["sum_nll"]/metric["target_count"], "observation mean NLL")
        close(metric["ppl"], math.exp(metric["mean_nll"]), "observation perplexity")
        if ep:
            eq([metric["epoch"],metric["successful_updates"]], [ep,epoch_successes[ep-1]], "epoch counter")
    return {"attempted_updates":attempt, "successful_updates":success,
            "targets_consumed":total_targets, "targets_updated":updated_targets,
            "train_targets_per_epoch":sum(target_counts.values()),
            "initial_train_mean_nll":hist["initial_train_sft"]["mean_nll"],
            "last_train_mean_nll":hist["epochs"][-1]["mean_nll"]}


def check_control(rows, history, report, cfg, train):
    z = cfg["zero_signal_control"]
    source = [r for r in rows if r["model"]=="sft" and r["split"]=="train" and r["method"]=="sample"]
    actual = stats(source, z["group_size"])
    eq(actual["all_zero_groups"], z["expected_all_zero_groups"], "historical zero groups")
    for k, v in actual.items():
        eq(report[k], v, "historical control " + k)
    blocks = chunks([r["id"] for r in train], z["batch_size_groups"])
    eq(len(history), len(blocks), "control history length")
    eq(len(history), z["attempted_updates"], "control attempted budget")
    for i, (row, block) in enumerate(zip(history, blocks), 1):
        eq(set(row), METRICS | {"record_ids"}, "control history fields")
        eq(row["record_ids"], block, "control train groups only")
        eq([row["attempted_steps"],row["successful_steps"],row["active_groups"],row["total_groups"]],
           [i,0,0,len(block)], "control counters")
        eq([row["updated"],row["skip_reason"]], [False,"no_signal"], "control skips optimizer")
        for key in ("loss","policy_loss","kl","clip_fraction","grad_norm","lr"):
            eq(row[key], None, "control no computation/update metric")
    eq(report["successful_updates"], 0, "control zero successes")
    eq(report["attempted_updates"], len(blocks), "control attempts")
    for key in ("model_sha256_before","model_sha256_after"):
        eq(report[key], cfg["initial_model_sha256"], "control unchanged weight digest")
    eq(report["optimizer_and_schedule_unchanged"], True, "reported control optimizer guard")
    eq(report["fresh_optimizer_state_count"], 0, "control no optimizer state")
    return {**actual, "attempted_updates":len(history), "successful_updates":0,
            "unchanged_model_sha256":report["model_sha256_after"]}


def check_training(rows, history, report, cfg, train, prompts, table, bootstrap_sha):
    g = cfg["grpo"]
    model = cfg["model"]
    by_round = {}
    ref_cache = {}
    seed_set = set()
    max_ref_diff = 0.0
    fields = {"round","id","sample_index","seed","prompt_ids","generated_ids","stop_reason",
              "old_model_sha256","reference_model_sha256","old_logprobs","reference_logprobs"} | REWARD
    expected = [(rnd, r, i) for rnd in range(1, g["rounds"]+1)
                for r in train for i in range(g["group_size"])]
    eq(len(rows), len(expected), "all GRPO rollouts")
    for row, (rnd, rec, i) in zip(rows, expected):
        eq(set(row), fields, "train rollout schema")
        eq([row["round"],row["id"],row["sample_index"]], [rnd,rec["id"],i],
           "ordered train rollouts")
        seed = ch28_seed(g["train_rollout_seed"], rnd, rec["id"], i)
        eq(row["seed"], seed, "independent round seed")
        require(seed not in seed_set, "unique training sample seeds")
        seed_set.add(seed)
        n = raw_reward(row, rec, prompts[rec["id"]], table, g["max_new_tokens"],
                       model["context_length"], display=False)
        eq(row["reference_model_sha256"], bootstrap_sha, "fixed bootstrap reference")
        digest_string(row["old_model_sha256"])
        for name in ("old_logprobs","reference_logprobs"):
            probs = row[name]
            require(type(probs) is list and len(probs)==n, name + " exactly one per actual action")
            for value in probs:
                number(value, name, maximum=0)
        if rnd==1:
            eq(row["old_model_sha256"], bootstrap_sha, "round one starts bootstrap")
            eq(row["old_logprobs"], row["reference_logprobs"], "round one reference == old distribution")
        # scoring the same prefix under the fixed reference: a consistency check, not a rerun of the logits.
        prefix = tuple(row["prompt_ids"])
        for token, value in zip(row["generated_ids"], row["reference_logprobs"]):
            key = (prefix, token)
            if key in ref_cache:
                diff = abs(value - ref_cache[key])
                max_ref_diff = max(diff, max_ref_diff)
                close(value, ref_cache[key], "fixed reference repeated identical prefix/action",
                      abs_tol=2e-5, rel_tol=0)
            else:
                ref_cache[key] = value
            prefix += (token,)
        by_round.setdefault(rnd, []).append(row)
    eq(len(history), g["potential_updates"], "fixed GRPO optimizer attempt budget")
    metrics_report = report["grpo"]
    eq(metrics_report["reference_model_sha256"], bootstrap_sha, "fixed reference lineage")
    success, attempt = 0, 0
    model_sha = bootstrap_sha
    rounds = []
    skips = Counter()
    for rnd in range(1,g["rounds"]+1):
        rr = by_round[rnd]
        summary = stats(rr, g["group_size"])
        eq(summary["samples"], g["rollouts_per_round"], "round budget")
        old_sha = model_sha
        eq({row["old_model_sha256"] for row in rr}, {old_sha}, "one old snapshot per round")
        groups = defaultdict(list)
        for row in rr:
            groups[row["id"]].append(row["reward"])
        blocks = chunks([r["id"] for r in train], g["batch_size_groups"])
        start_attempts, start_successes = attempt, success
        for pass_number in range(1,g["passes_per_round"]+1):
            for block in blocks:
                row = history[attempt]
                attempt += 1
                eq(set(row), METRICS | {"round","pass","record_ids","model_sha256_before","model_sha256_after"},
                   "GRPO history fields")
                eq([row["round"],row["pass"],row["record_ids"],row["attempted_steps"]],
                   [rnd,pass_number,block,attempt], "round/pass/ordered chunk")
                mixed = sum(0<sum(groups[rid])<g["group_size"] for rid in block)
                eq([row["active_groups"],row["total_groups"]], [mixed,len(block)], "active groups from rewards")
                eq(row["model_sha256_before"], model_sha, "contiguous recorded model lineage")
                digest_string(row["model_sha256_after"])
                if mixed == 0:
                    eq([row["updated"],row["skip_reason"]], [False,"no_signal"], "no-signal skipped")
                    eq(row["model_sha256_after"], model_sha, "no-signal unchanged weight")
                    for key in ("loss","policy_loss","kl","clip_fraction","grad_norm","lr"):
                        eq(row[key], None, "no-signal no update metric")
                    skips["no_signal"] += 1
                else:
                    # this reference experiment ran with no numeric skip.
                    eq(row["updated"], True, "mixed chunk completed in reference experiment")
                    eq(row["skip_reason"], None, "successful skip_reason")
                    success += 1
                    number(row["loss"], "GRPO total loss")
                    number(row["policy_loss"], "GRPO policy loss")
                    number(row["kl"], "GRPO KL", minimum=-1e-12)
                    number(row["clip_fraction"], "GRPO clipping fraction", minimum=0, maximum=1)
                    number(row["grad_norm"], "GRPO gradient norm", minimum=0)
                    close(row["loss"], row["policy_loss"]+g["beta"]*row["kl"], "logged objective sum")
                    close(row["lr"], lr_at(g,g["potential_updates"],success), "successful-step schedule")
                    require(row["model_sha256_after"] != model_sha, "recorded successful step changed weight digest")
                eq(row["successful_steps"], success, "cumulative successful steps")
                model_sha = row["model_sha256_after"]
        rounds.append({"round":rnd, **summary, "attempted_updates":attempt-start_attempts,
                       "successful_updates":success-start_successes, "old_model_sha256":old_sha,
                       "terminal_model_sha256":model_sha})
    eq(metrics_report["rounds"], rounds, "independent round summaries")
    eq(metrics_report["attempted_updates"], attempt, "GRPO total attempts")
    eq(metrics_report["successful_updates"], success, "GRPO total successes")
    eq(metrics_report["skipped_updates"], attempt-success, "GRPO total skips")
    eq(metrics_report["skip_reasons"], dict(skips), "GRPO reason counts")
    eq(metrics_report["checkpoint"]["model_sha256"], model_sha, "terminal history reaches checkpoint")
    return {"rounds":rounds, "attempted_updates":attempt, "successful_updates":success,
            "skipped_updates":attempt-success, "train_rollouts":len(rows),
            "actual_generated_actions":sum(len(row["generated_ids"]) for row in rows),
            "unique_rollout_seeds":len(seed_set), "reference_prefix_action_entries":len(ref_cache),
            "max_repeated_reference_logprob_abs_diff":max_ref_diff, "terminal_model_sha256":model_sha}


def check_eval(rows, source, report, cfg, records, prompts, table):
    g = cfg["evaluation"]
    expected = [(name, split, rec, i) for name in MODELS for split in SPLITS
                for rec in records[split] for i in range(1+g["samples_per_prompt"])]
    eq(len(rows), len(expected), "complete terminal/control evaluation inventory")
    alias = [{**r,"model":"control_sft"} for r in source if r["model"]=="sft"]
    eq(rows[:len(alias)], alias, "exact prior control rows, not a new result")
    for row, (name, split, rec, i) in zip(rows, expected):
        fields = {"model","split","id","language","group_id","method","sample_index","seed",
                  "temperature","top_k","prompt_ids","generated_ids","text","stop_reason","utf8_valid"}|REWARD
        if name == "control_sft":
            fields |= {"operation","operands"}
        eq(set(row), fields, "evaluation row schema")
        eq([row["model"],row["split"],row["id"],row["sample_index"]],
           [name,split,rec["id"],i], "evaluation row order/ID")
        eq([row["language"],row["group_id"]], [rec["language"],rec["group_id"]], "evaluation provenance")
        eq(row["method"], "greedy" if i==0 else "sample", "evaluation method")
        eq(row["temperature"], g["greedy_temperature"] if i==0 else g["sample_temperature"], "temperature")
        eq(row["top_k"], None, "full legal action support")
        eq(row["seed"], ch27_seed(g["seed"],rec["id"],i), "independent paired seed")
        raw_reward(row,rec,prompts[rec["id"]],table,g["max_new_tokens"],cfg["model"]["context_length"],display=True)
    summaries, paired = [], []
    for name in MODELS:
        for split in SPLITS:
            for method in ("greedy","sample"):
                subset = [r for r in rows if (r["model"],r["split"],r["method"])==(name,split,method)]
                width = 1 if method=="greedy" else g["samples_per_prompt"]
                x = stats(subset, width)
                summary = {"model":name,"split":split,"method":method,
                           "attempts":x["samples"],"prompts":x["groups"],"correct":x["correct"],
                           "reward_mean":x["correct"]/x["samples"],"reason_counts":x["reason_counts"]}
                for key in ("mixed_groups","all_zero_groups","all_one_groups"):
                    summary[key] = x[key] if method=="sample" else None
                summaries.append(summary)
    eq(report["eval_summary"], summaries, "independent evaluation summaries")
    index = {(r["model"],r["split"],r["method"]):r for r in summaries}
    deltas = []
    for split in SPLITS:
        for method in ("greedy","sample"):
            a,b = index["bootstrap",split,method], index["grpo",split,method]
            deltas.append({"split":split,"method":method,"correct_delta":b["correct"]-a["correct"],"attempts":b["attempts"]})
            arows = [r for r in rows if (r["model"],r["split"],r["method"])==("bootstrap",split,method)]
            brows = [r for r in rows if (r["model"],r["split"],r["method"])==("grpo",split,method)]
            pairs = [(a["reward"],b["reward"]) for a,b in zip(arows,brows)]
            paired.append({"split":split,"method":method,"same_correct":pairs.count((1,1)),
                           "same_wrong":pairs.count((0,0)),"reward_up":pairs.count((0,1)),
                           "reward_down":pairs.count((1,0)),
                           "same_raw_generated_ids":sum(a["generated_ids"]==b["generated_ids"]
                                                        for a,b in zip(arows,brows))})
    eq(report["grpo_minus_bootstrap"], deltas, "terminal comparison deltas")
    return {"rollouts":len(rows), "aliased_ch27_control_rollouts":len(alias),
            "new_terminal_rollouts":len(rows)-len(alias),
            "summary":summaries, "deltas":deltas, "paired_outcomes":paired}


def audit(artifacts: Path):
    report = load(artifacts/"ch28_report.json")
    cfg = load(CONFIG)
    eq(sha(CONFIG.read_bytes()), CONFIG_SHA, "fixed CH28 config")
    eq(report["config_sha256"], CONFIG_SHA, "reported config SHA")
    eq(report["config"], cfg, "reported fixed config")
    eq([report["chapter"],report["status"]], [28,"PASS"], "report status")
    eq(cfg["protocol_frozen_before_experiments"], True, "recorded fixed protocol")
    for name, reference in cfg["references"].items():
        eq(sha((ROOT/reference["path"]).read_bytes()), reference["sha256"], "source hash " + name)
    eq(set(report["artifacts"]), FILES, "artifact inventory")
    for path, expected in report["artifacts"].items():
        verify_meta(artifacts/path, expected)
    cfg27 = load(ROOT/cfg["references"]["ch27_config"]["path"])
    r27 = load(ROOT/cfg["references"]["ch27_report"]["path"])
    sources = audit_sources(cfg27, r27)
    eq(sources["sft"]["model_sha256"], cfg["initial_model_sha256"], "raw selected SFT digest")
    eq(report["model"], load(ROOT/cfg["references"]["sft_report"]["path"])["checkpoint"]["binding"]["model_config"],
       "source model architecture")
    eq(report["parameters"], cfg["model"]["parameters"], "reported count")
    records, prompts, _ = audit_data(cfg27, r27)
    eq(report["frozen_data"], r27["frozen_data"], "held-out metadata and prompt lineage")
    eq(report["frozen_data"]["fingerprint"], cfg["dataset_fingerprint"], "data fingerprint")
    source = read_jsonl(ROOT/cfg["references"]["ch27_rollouts"]["path"])
    prior_check = check_rollouts(source, records, prompts, cfg27)
    eq(cfg["evaluation"]["seed"], cfg27["seed"], "paired evaluation base seed")
    eq({k:cfg["evaluation"][k] for k in ("greedy_temperature","sample_temperature",
                                         "max_new_tokens","samples_per_prompt","top_k")},
       {k:cfg27["generation"][k] for k in ("greedy_temperature","sample_temperature",
                                         "max_new_tokens","samples_per_prompt","top_k")},
       "paired evaluation protocol")
    control = check_control(source, read_jsonl(artifacts/"ch28_control_history.jsonl"),
                            report["zero_signal_control"], cfg, records["train"])
    bootstrap = check_bootstrap(read_jsonl(artifacts/"ch28_bootstrap_history.jsonl"),
                                report,cfg,records["train"],prompts)
    boot = check_checkpoint(artifacts/"ch28_bootstrap.ckpt",report["bootstrap"]["checkpoint"],
                            cfg,report["model"],"bootstrap",cfg["initial_model_sha256"],
                            bootstrap["attempted_updates"],bootstrap["successful_updates"])
    table = vocab_bytes()
    train = check_training(read_jsonl(artifacts/"ch28_train_rollouts.jsonl"),
                           read_jsonl(artifacts/"ch28_grpo_history.jsonl"),report,
                           cfg,records["train"],prompts,table,boot["model_sha256"])
    terminal = check_checkpoint(artifacts/"ch28_grpo.ckpt",report["grpo"]["checkpoint"],
                                cfg,report["model"],"grpo",boot["model_sha256"],
                                train["attempted_updates"],train["successful_updates"])
    eq(terminal["model_sha256"], train["terminal_model_sha256"], "raw terminal fingerprint")
    evaluation = check_eval(read_jsonl(artifacts/"ch28_eval_rollouts.jsonl"),source,report,
                            cfg,records,prompts,table)
    return {"chapter":28,"status":"PASS",
            "method":"independent stdlib-only structural, lineage, and numerical consistency audit",
            "config_sha256":CONFIG_SHA, "report":meta(artifacts/"ch28_report.json"),
            "audited_artifacts":report["artifacts"], "data_fingerprint":cfg["dataset_fingerprint"],
            "source_sft":sources["sft"], "prior_ch27_rollout_checks":prior_check,
            "encoded_train_val_prompts":len(prompts),"control":control,"bootstrap":bootstrap,
            "bootstrap_checkpoint":boot,"grpo":train,"terminal_checkpoint":terminal,
            "evaluation":evaluation, "test_tokenizations_by_audit":0,"model_forwards_by_audit":0,
            "scope_limitations":[
                "Verifies exact file hashes, recorded lineage, raw tensor shapes/digests, record order, IDs, arithmetic rewards, counters, and logged schedule/objective sum.",
                "Does not independently execute generation, gradients or optimizer; intermediate weight digests and successful-step metrics are recorded claims cross-checked for consistency.",
                "Does not certify training correctness, generalization, or reasoning; test data are not tokenized/scored/inferred.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT/"artifacts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.artifacts)
    output = args.output or args.artifacts/"ch28_independent_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False)+"\n", encoding="utf-8")
    print("PASS independent CH28 audit:", result["grpo"]["train_rollouts"], "GRPO rollouts;",
          result["evaluation"]["rollouts"], "evaluation rows;",
          result["bootstrap"]["attempted_updates"], "bootstrap windows;",
          result["grpo"]["attempted_updates"], "GRPO attempts; raw two-stage weight lineage.")
    print("SHA-256", sha(output.read_bytes()))


if __name__ == "__main__":
    main()
