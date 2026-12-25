"""CH27: checking an arithmetic reward from real generation, without any parameter update."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from run_ch23 import ROOT, require, file_meta, digest, write_json, write_csv
from run_ch23 import open_selected_checkpoint as open_base
from run_ch26 import prepare as prepare_dpo, open_dpo_selected_checkpoint as open_dpo
from arabic_llm.chat_generation import generate_chat
from arabic_llm.chat_template import encode_prompt
from arabic_llm.rlvr_data import load_rlvr_splits
from arabic_llm.rlvr_reward import score_completion, run_reward_fixtures
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.tokenizer import ByteBPETokenizer

CONFIG = ROOT / "configs/evaluation/ch27.json"
CONFIG_SHA256 = "7d9d4571ed154f797f12635c96147308339826d9ec5dc7befd80189d1d015b37"
FILES = ("ch27_report.json", "ch27_rollouts.jsonl", "ch27_summary.csv")
REASONS = ("correct", "incorrect", "malformed", "invalid_utf8", "incomplete", "invalid_tokens")
MODELS = ("base", "sft", "dpo")
SPLITS = ("train", "val")


def load_config():
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH27 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for key, ref in cfg["references"].items():
        require(file_meta(ROOT / ref["path"])["sha256"] == ref["sha256"], f"CH27 dependency: {key}")
    return cfg


def path(cfg, key):
    return ROOT / cfg["references"][key]["path"]


def prepare_data(cfg, tokenizer, context):
    # a check of the schema and fingerprints of all the splits, and tokenizing train and val only.
    data = load_rlvr_splits(ROOT)
    counts = {s: len(records) for s, records in data.splits.items()}
    require(counts == cfg["split_counts"], "CH27 frozen split sizes")
    records = {s: tuple(data.splits[s]) for s in SPLITS}
    prompt_ids = {}
    for split in SPLITS:
        for record in records[split]:
            require(record.id not in prompt_ids, "duplicate RLVR prompt id")
            prompt = encode_prompt(tokenizer, record.messages, max_tokens=context)
            require(len(prompt.ids) + cfg["generation"]["max_new_tokens"] <= context,
                    "CH27 fixed prompt exceeds full generation budget")
            prompt_ids[record.id] = tuple(prompt.ids)
    meta = {"fingerprint": data.fingerprint, "split_fingerprints": dict(data.split_fingerprints),
            "counts": counts, "encoded_prompt_counts": {s: len(r) for s, r in records.items()},
            "prompt_plan_sha256": digest(prompt_ids), "max_prompt_tokens": max(map(len, prompt_ids.values())),
            "test_tokens_encoded": 0, "test_model_evaluations": 0,
            "instruction_test_tokens_encoded": 0, "instruction_test_model_evaluations": 0,
            "preference_test_tokens_encoded": 0, "preference_test_model_evaluations": 0,
            "pretraining_test_tokens_encoded": 0, "pretraining_test_model_evaluations": 0}
    return records, prompt_ids, meta


def rollout_seed(cfg, record_id, sample_index):
    # independent of the random hash() and of the model's identity.
    material = f'{cfg["seed"]}|{record_id}|{sample_index}'.encode("utf-8")
    return int.from_bytes(sha256(material).digest()[:8], "big") & ((1 << 63) - 1)


def guard_model(model, expected):
    require(model_digest(model) == expected and not any(p.grad is not None for p in model.parameters()),
            "model weights/gradients changed")
    require(not any(p.requires_grad for p in model.parameters()), "probe parameters must remain frozen")
    require(not any(m.training for m in model.modules()), "probe model must remain in eval")


def probe_model(name, model, report, cfg, tokenizer, records, prompt_ids):
    c = report["checkpoint"]
    expected = c["model_sha256"]
    require(model.config.vocab_size == cfg["model"]["vocab_size"]
            and model.config.context_length == cfg["model"]["context_length"]
            and sum(p.numel() for p in model.parameters()) == cfg["model"]["parameters"]
            and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
            and torch.get_num_threads() == cfg["threads"] and torch.are_deterministic_algorithms_enabled(),
            "CH27 unsupported model/CPU contract")
    model.requires_grad_(False)
    model.eval()
    guard_model(model, expected)
    gen_cfg = cfg["generation"]
    rng_before = torch.get_rng_state().clone()
    py_before = random.getstate()
    checkpoint_before = file_meta(path(cfg, name + "_checkpoint"))["sha256"]
    rows = []
    for split in SPLITS:
        for record in records[split]:
            for i in range(1 + gen_cfg["samples_per_prompt"]):
                greedy = i == 0
                seed = rollout_seed(cfg, record.id, i)
                temperature = 0.0 if greedy else gen_cfg["sample_temperature"]
                result = generate_chat(model, tokenizer, record.messages, seed=seed, temperature=temperature,
                                       top_k=None, max_new_tokens=gen_cfg["max_new_tokens"],
                                       tokenizer_path=path(cfg, "tokenizer"))
                require(result.prompt_ids == prompt_ids[record.id]
                        and result.ids == result.prompt_ids + result.generated_ids,
                        "returned prompt/completion framing mismatch")
                reward = score_completion(tokenizer, result.generated_ids, record.spec, stop_reason=result.stop_reason)
                require(reward.expected == record.expected and reward.reward in (0, 1)
                        and reward.reason in REASONS, "reward contract mismatch")
                rows.append({"model": name, "split": split, "id": record.id, "group_id": record.group_id,
                             "language": record.language, "operation": record.spec.operation,
                             "operands": list(record.spec.operands), "expected": record.expected,
                             "method": "greedy" if greedy else "sample", "sample_index": i, "seed": seed,
                             "temperature": temperature, "top_k": None,
                             "prompt_ids": list(result.prompt_ids), "generated_ids": list(result.generated_ids),
                             "stop_reason": result.stop_reason, "text": result.text,
                             "utf8_valid": result.utf8_valid, "reward": reward.reward,
                             "reason": reward.reason, "parsed": reward.parsed})
            require(torch.equal(rng_before, torch.get_rng_state()) and py_before == random.getstate(),
                    "global RNG changed during generation")
    guard_model(model, expected)
    require(checkpoint_before == file_meta(path(cfg, name + "_checkpoint"))["sha256"],
            "checkpoint file was modified")
    meta = {"model_sha256_before": expected, "model_sha256_after": model_digest(model),
            "checkpoint_sha256": checkpoint_before,
            "checkpoint_path": cfg["references"][name + "_checkpoint"]["path"],
            "source_report_sha256": cfg["references"][name + "_report"]["sha256"],
            "selected_epoch": c["selected_epoch"], "parameter_count": sum(p.numel() for p in model.parameters()),
            "frozen": True, "eval_mode": True, "gradients_absent": True,
            "python_rng_unchanged": True, "torch_rng_unchanged": True, "checkpoint_file_unchanged": True}
    return rows, meta


def write_rollouts(file, rows):
    with file.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                 separators=(",", ":")) + "\n")


def summary_rows(rows, cfg):
    result = []
    for name in MODELS:
        for split in SPLITS:
            for method in ("greedy", "sample"):
                subset = [r for r in rows if r["model"] == name and r["split"] == split and r["method"] == method]
                per_id = defaultdict(list)
                for r in subset:
                    per_id[r["id"]].append(r["reward"])
                expected_per_id = 1 if method == "greedy" else cfg["generation"]["samples_per_prompt"]
                require(len(per_id) == cfg["split_counts"][split]
                        and all(len(v) == expected_per_id for v in per_id.values()), "rollout coverage mismatch")
                hits = sum(r["reward"] for r in subset)
                reasons = Counter(r["reason"] for r in subset)
                counts = [sum(v) for v in per_id.values()] if method == "sample" else []
                result.append({"model": name, "split": split, "method": method, "prompts": len(per_id),
                               "attempts": len(subset), "correct": hits, "reward_mean": hits / len(subset),
                               **{"reason_" + reason: reasons[reason] for reason in REASONS},
                               "mixed_groups": sum(0 < c < expected_per_id for c in counts),
                               "all_zero_groups": sum(c == 0 for c in counts),
                               "all_one_groups": sum(c == expected_per_id for c in counts)})
    return result


def candidate_selection(summaries):
    rows = {r["model"]: r for r in summaries
            if r["split"] == "train" and r["method"] == "sample" and r["model"] in ("sft", "dpo")}
    require(set(rows) == {"sft", "dpo"}, "candidate coverage")
    selected = max(("sft", "dpo"), key=lambda n: (rows[n]["mixed_groups"], rows[n]["correct"], n == "sft"))
    return {"eligible": ["sft", "dpo"], "split": "train", "method": "sample",
            "criteria": ["maximize mixed_groups", "maximize correct", "prefer sft on exact tie"],
            "comparison": {n: {"mixed_groups": rows[n]["mixed_groups"], "correct": rows[n]["correct"]}
                           for n in ("sft", "dpo")},
            "selected": selected, "selected_signal_present": rows[selected]["mixed_groups"] > 0,
            "note": "Chapter 28 starting candidate only; reward variance at these sampled prompts does not establish reasoning, generalization, or future training success."}


def base_worker(output):
    cfg = load_config()
    restored, report, _ = open_base(path(cfg, "base_checkpoint"), path(cfg, "base_report"))
    model = restored.engine.model
    del restored
    tokenizer = ByteBPETokenizer.load(path(cfg, "tokenizer"))
    records, prompts, meta = prepare_data(cfg, tokenizer, model.config.context_length)
    rows, model_meta = probe_model("base", model, report, cfg, tokenizer, records, prompts)
    write_json(output, {"data_meta": meta, "rows": rows, "model_meta": model_meta})


def execute(output):
    cfg = load_config()
    # CH23.prepare sets interop threads once; so base is checked in a new process.
    with TemporaryDirectory() as temp:
        temp_path = Path(temp) / "base_worker.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--base-worker", str(temp_path)], check=True)
        base = json.loads(temp_path.read_bytes())
    prepared = prepare_dpo()
    require(prepared["sft_report"]["checkpoint"]["sha256"] == cfg["references"]["sft_checkpoint"]["sha256"],
            "unexpected SFT selected weights in DPO lineage")
    model, dpo_report, _ = open_dpo(path(cfg, "dpo_checkpoint"), path(cfg, "dpo_report"), prepared=prepared)
    tokenizer = prepared["tokenizer"]
    records, prompts, meta = prepare_data(cfg, tokenizer, prepared["profile"].context_length)
    require(meta == base["data_meta"], "isolated base data plan mismatch")
    fixtures = run_reward_fixtures()
    require(len(fixtures) >= 24 and all(f["passed"] for f in fixtures), "RLVR fixture failure")
    rows, models = list(base["rows"]), {"base": base["model_meta"]}
    for name, candidate, report in (("sft", prepared["reference"], prepared["sft_report"]),
                                   ("dpo", model, dpo_report)):
        model_rows, model_meta = probe_model(name, candidate, report, cfg, tokenizer, records, prompts)
        rows.extend(model_rows)
        models[name] = model_meta
    require(len(rows) == cfg["budget"]["rollouts"] and len({(r["model"], r["id"], r["sample_index"]) for r in rows}) == len(rows),
            "CH27 rollout budget or uniqueness")
    lookup = {rec.id: rec for split in SPLITS for rec in records[split]}
    splits = {rec.id: split for split in SPLITS for rec in records[split]}
    require(len({rollout_seed(cfg, rid, i) for rid in lookup
                 for i in range(1 + cfg["generation"]["samples_per_prompt"])}) == cfg["budget"]["rollouts"] // 3,
            "seed collision")
    for r in rows:
        # a second check of the reward, independent of the text display; relinking the row to the data plan.
        rec = lookup[r["id"]]
        require(r["split"] == splits[rec.id] and r["prompt_ids"] == list(prompts[rec.id])
                and r["seed"] == rollout_seed(cfg, rec.id, r["sample_index"]), "rollout plan mismatch")
        require(r["expected"] == rec.expected and r["language"] == rec.language
                and r["group_id"] == rec.group_id and r["operation"] == rec.spec.operation
                and r["operands"] == list(rec.spec.operands), "rollout arithmetic provenance mismatch")
        check = score_completion(tokenizer, r["generated_ids"], rec.spec, stop_reason=r["stop_reason"])
        require(asdict(check) == {k: r[k] for k in ("expected", "reward", "reason", "parsed")},
                "rollout reward recomputation differs")
    summaries = summary_rows(rows, cfg)
    selected = candidate_selection(summaries)
    output.mkdir(parents=True, exist_ok=True)
    write_rollouts(output / FILES[1], rows)
    write_csv(output / FILES[2], summaries)
    report = {"chapter": 27, "status": "PASS", "config_sha256": CONFIG_SHA256, "config": cfg,
              "environment": {"torch": torch.__version__, "device": "cpu", "dtype": "float32",
                              "deterministic_algorithms": True, "threads": cfg["threads"]},
              "frozen_data": meta, "models": models, "reward_fixtures": fixtures,
              "budget": {"rollouts": len(rows), "greedy": sum(r["method"] == "greedy" for r in rows),
                         "sample": sum(r["method"] == "sample" for r in rows), "model_updates": 0},
              "summaries": summaries, "candidate_selection": selected,
              "artifacts": {f: file_meta(output / f) for f in FILES[1:]},
              "limitations": ["Final-answer integer verification only; not verification of a reasoning trace.",
                              "A correct completion may be a lucky guess; a failed format may obscure correct intent.",
                              "Tiny fixed bilingual train/val data; test only schema/hash checks, not tokenized or scored.",
                              "No reinforcement-learning optimization in CH27; no claim of model improvement here.",
                              "Sampled success fraction is not greedy accuracy or pass@k; mixed groups counted per prompt (4 samples)."]}
    write_json(output / FILES[0], report)
    for r in summaries:
        print(f'{r["model"]:4s} {r["split"]:5s} {r["method"]:6s}: {r["correct"]}/{r["attempts"]}'
              f' mixed={r["mixed_groups"]} zero={r["all_zero_groups"]} one={r["all_one_groups"]}')
    print(f'PASS CH27: {len(rows)} real generations; CH28 candidate={selected["selected"]}; no parameter updates')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    p.add_argument("--base-worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.base_worker is not None:
        base_worker(args.base_worker)
    else:
        require(not any((args.output_dir / f).exists() for f in FILES), "CH27 outputs already exist; select a fresh directory")
        execute(args.output_dir)


if __name__ == "__main__":
    main()
