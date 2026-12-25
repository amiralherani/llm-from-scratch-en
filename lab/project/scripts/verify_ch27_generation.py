"""CH27: an independent numeric check of a generation sample fixed in advance from train/val.

We rebuild BPE and the prompt template from the raw merges file. We call the model's
FP32 pass directly, not generate_chat or _next_token. We build an FP64 distribution with a
BOS/PAD mask, then exp/division by the sum, and use a local generator with the same seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct

import torch

from run_ch26 import prepare as prepare_dpo, open_dpo_selected_checkpoint
from arabic_llm.sft_checkpoint import model_digest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/evaluation/ch27.json"
CONFIG_SHA256 = "7d9d4571ed154f797f12635c96147308339826d9ec5dc7befd80189d1d015b37"
ORACLE = "ch27_generation_oracle.json"
# these choices were fixed before seeing the generation results: the first group
# in order in each split, both languages, greedy and the first sample in both models.
GROUPS = {"train": "ch27-g01-add", "val": "ch27-g13-add"}
RECORD_IDS = {
    "train": ("ch27-01-ar", "ch27-01-en"),
    "val": ("ch27-13-ar", "ch27-13-en"),
}
MODELS = ("sft", "dpo")
SAMPLE_INDICES = (0, 1)
PAD, BOS, EOS = 256, 257, 258
MASS_TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_path(cfg, key):
    return ROOT / cfg["references"][key]["path"]


def load_config(artifacts):
    require(sha(CONFIG) == CONFIG_SHA256, "CH27 oracle frozen config changed")
    cfg = json.loads(CONFIG.read_bytes())
    for name, ref in cfg["references"].items():
        require(sha(ROOT / ref["path"]) == ref["sha256"], f"source hash: {name}")
    report = json.loads((artifacts / "ch27_report.json").read_bytes())
    require(report["chapter"] == 27 and report["status"] == "PASS"
            and report["config_sha256"] == CONFIG_SHA256 and report["config"] == cfg,
            "CH27 report/config binding")
    for name, meta in report["artifacts"].items():
        require(sha(artifacts / name) == meta["sha256"], f"report artifact hash: {name}")
    return cfg, report


def independent_bpe(path):
    """Building the byte table and each merge's rank, without ByteBPETokenizer.encode/decode."""
    raw = json.loads(path.read_bytes())
    require(raw["special_tokens"] == {"pad": PAD, "bos": BOS, "eos": EOS},
            "special IDs")
    token_bytes = {i: bytes([i]) for i in range(256)}
    ranks = {}
    for rank, pair_value in enumerate(raw["merges"]):
        pair = tuple(pair_value)
        require(len(pair) == 2 and all(i in token_bytes for i in pair) and pair not in ranks,
                "invalid raw merge")
        new_id = 259 + rank
        ranks[pair] = rank
        token_bytes[new_id] = token_bytes[pair[0]] + token_bytes[pair[1]]
    require(raw["vocab_size"] == 259 + len(ranks), "raw BPE vocabulary size")
    return ranks, token_bytes


def encode_segment(text, ranks):
    """Priority to the lowest merge rank among the current pairs, without merging across boundaries."""
    ids = list(text.encode("utf-8", errors="strict"))
    while len(ids) >= 2:
        adjacent = set(zip(ids, ids[1:]))
        possible = [pair for pair in adjacent if pair in ranks]
        if not possible:
            break
        selected = min(possible, key=lambda pair: ranks[pair])
        new_id = 259 + ranks[selected]
        merged = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == selected:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        ids = merged
    return ids


def independent_prompt(messages, ranks):
    require([m["role"] for m in messages] == ["system", "user"], "RLVR prompt role framing")
    ids = [BOS]
    for message in messages:
        ids += encode_segment("[" + message["role"] + "]\n", ranks)
        ids += encode_segment(message["content"], ranks)
        ids.append(EOS)
    ids += encode_segment("[assistant]\n", ranks)
    require(ids.count(BOS) == 1 and ids.count(EOS) == len(messages)
            and PAD not in ids and ids[-1] != EOS, "RLVR independent prompt topology")
    return ids


def records_for_subset(cfg):
    manifest_path = config_path(cfg, "dataset_manifest")
    manifest = json.loads(manifest_path.read_bytes())
    # we do not read or tokenize the CH27 test file here; the previous runner reviews its schema only.
    result = {}
    for split, ids in RECORD_IDS.items():
        path = manifest_path.parent / (split + ".jsonl")
        require(sha(path) == manifest["files"][split]["sha256"], f"{split} hash")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        found = {r["id"]: r for r in rows if r["group_id"] == GROUPS[split]}
        require(set(found) == set(ids), f"predeclared subset changed: {split}")
        for id_value in ids:
            rec = found[id_value]
            require(rec["language"] in ("ar", "en") and rec["id"].endswith("-" + rec["language"]),
                    "subset language")
            result[(split, id_value)] = rec
    return result


def independent_seed(cfg, id_value, sample_index):
    digest = hashlib.sha256(("%s|%s|%s" % (cfg["seed"], id_value, sample_index)).encode("utf-8")).digest()
    return struct.unpack(">Q", digest[:8])[0] & (2**63 - 1)


def independent_distribution(row, temperature):
    """Computing probabilities independently, without torch.softmax and without CH25's token-choice logic."""
    require(row.ndim == 1 and torch.isfinite(row).all().item(), "finite logits row")
    values = row.to(dtype=torch.float64)
    allowed = torch.ones(values.shape, dtype=torch.bool)
    allowed[PAD] = allowed[BOS] = False
    ids = torch.nonzero(allowed, as_tuple=True)[0]  # IDs in ascending order
    valid_values = values[ids]
    probs = torch.zeros_like(values)
    if temperature == 0.0:
        # torch.argmax picks the first maximum; this is the smallest-ID tie rule.
        probs[ids[torch.argmax(valid_values)]] = 1.0
    else:
        require(temperature == 1.0, "unapproved sample temperature")
        shifted = (valid_values - torch.max(valid_values)) / temperature
        weights = torch.exp(shifted)
        probs[ids] = weights / torch.sum(weights)
    require(torch.isfinite(probs).all().item() and bool(torch.all(probs >= 0).item()),
            "finite nonnegative action distribution")
    pad_prob = probs[PAD].item()
    bos_prob = probs[BOS].item()
    total = torch.sum(probs).item()
    support_mass = torch.sum(probs[ids]).item()
    require(pad_prob == bos_prob == 0 and abs(total - 1) <= MASS_TOL
            and abs(support_mass - 1) <= MASS_TOL, "mask / normalization mismatch")
    return probs, {"pad_probability": pad_prob, "bos_probability": bos_prob,
                   "total_probability": total, "allowed_probability": support_mass}


@torch.inference_mode()
def direct_rollout(model, prompt, cfg, temperature, seed, token_bytes):
    ids = list(prompt)
    generated = []
    steps = []
    ctx = cfg["model"]["context_length"]
    v = cfg["model"]["vocab_size"]
    budget = cfg["generation"]["max_new_tokens"]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    require(len(ids) + budget <= ctx, "subset prompt exceeds generation budget")
    for step in range(min(budget, ctx - len(ids))):
        n = len(ids)
        x = torch.tensor([ids], dtype=torch.long, device="cpu")
        z = model(x, segment_ids=torch.zeros((1, n), dtype=torch.long),
                  position_ids=torch.arange(n, dtype=torch.long).reshape(1, n),
                  valid_mask=torch.ones((1, n), dtype=torch.bool))
        require(z.shape == (1, n, v) and z.dtype == torch.float32 and z.device.type == "cpu",
                "direct model forward contract")
        probs, diag = independent_distribution(z[0, -1, :], temperature)
        if temperature == 0.0:
            chosen = int(torch.argmax(probs).item())
        else:
            chosen = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        require(chosen not in (PAD, BOS) and probs[chosen].item() > 0, "sampled forbidden action")
        steps.append({"step": step, "token_id": chosen, "token_probability": probs[chosen].item(), **diag})
        ids.append(chosen)
        generated.append(chosen)
        if chosen == EOS:
            break
    if generated and generated[-1] == EOS:
        reason = "eos"
        raw_ids = generated[:-1]
    else:
        reason = "context_limit" if len(ids) == ctx else "max_new_tokens"
        raw_ids = generated
    # one decode for the whole raw byte stream; we do not drop a suspicious token or broken UTF-8.
    require(all(i in token_bytes for i in raw_ids), "ordinary output tokens")
    raw = b"".join(token_bytes[i] for i in raw_ids)
    try:
        text = raw.decode("utf-8", errors="strict")
        valid = True
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        valid = False
    return {"prompt_ids": list(prompt), "generated_ids": generated,
            "stop_reason": reason, "raw_completion_hex": raw.hex(),
            "text": text, "utf8_valid": valid, "steps": steps}


def compare_transcripts(artifacts, cfg, report, result):
    rows = [json.loads(line) for line in (artifacts / "ch27_rollouts.jsonl").read_text(
        encoding="utf-8").splitlines()]
    require(len(rows) == cfg["budget"]["rollouts"]
            and all(r["split"] in ("train", "val") for r in rows),
            "runner rollout budget/splits")
    index = {(r["model"], r["split"], r["id"], r["sample_index"]): r for r in rows}
    require(len(index) == len(rows), "duplicate runner rollout")
    for row in result:
        lookup = (row["model"], row["split"], row["id"], row["sample_index"])
        expected = index[lookup]
        for key in ("group_id", "language", "seed", "temperature", "method",
                    "prompt_ids", "generated_ids", "stop_reason", "text", "utf8_valid"):
            require(row[key] == expected[key], f"independent transcript mismatch: {lookup} {key}")
        require(expected["top_k"] is None, "non-full action support in runner")
        row["matches_ch27_rollout"] = True


def build_oracle(artifacts):
    cfg, report = load_config(artifacts)
    require(cfg["generation"]["top_k"] is None
            and cfg["generation"]["sample_temperature"] == 1.0
            and cfg["generation"]["greedy_temperature"] == 0.0
            and cfg["generation"]["samples_per_prompt"] >= max(SAMPLE_INDICES),
            "oracle generation protocol")
    ranks, token_bytes = independent_bpe(config_path(cfg, "tokenizer"))
    records = records_for_subset(cfg)

    # the same trusted historical restore, once, to avoid resetting
    # the number of interop threads in the process. The CH26 setup re-tokenizes the earlier train/val
    # only; it passes no CH27 test samples or any earlier test to the model.
    prepared = prepare_dpo()
    dpo, dpo_report, _ = open_dpo_selected_checkpoint(
        config_path(cfg, "dpo_checkpoint"), config_path(cfg, "dpo_report"), prepared=prepared
    )
    models = {"sft": prepared["reference"], "dpo": dpo}
    selected = {"sft": prepared["sft_report"], "dpo": dpo_report}
    require(torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == cfg["threads"],
            "oracle CPU deterministic contract")
    rows = []
    model_checks = {}
    for name in MODELS:
        model = models[name]
        model.requires_grad_(False)
        model.eval()
        require(model.config.vocab_size == cfg["model"]["vocab_size"]
                and model.config.context_length == cfg["model"]["context_length"]
                and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
                "model configuration for direct oracle")
        initial = model_digest(model)
        checkpoint_path = config_path(cfg, name + "_checkpoint")
        original_file = sha(checkpoint_path)
        require(initial == selected[name]["checkpoint"]["model_sha256"]
                == report["models"][name]["model_sha256_before"],
                "oracle model lineage")
        rng = torch.get_rng_state().clone()
        py_rng = random.getstate()
        for split, ids in RECORD_IDS.items():
            for id_value in ids:
                record = records[(split, id_value)]
                prompt = independent_prompt(record["messages"], ranks)
                for sample_index in SAMPLE_INDICES:
                    seed = independent_seed(cfg, id_value, sample_index)
                    greedy = sample_index == 0
                    temperature = 0.0 if greedy else 1.0
                    result = direct_rollout(model, prompt, cfg, temperature, seed, token_bytes)
                    rows.append({"model": name, "split": split, "id": id_value,
                                 "group_id": record["group_id"], "language": record["language"],
                                 "sample_index": sample_index, "seed": seed,
                                 "temperature": temperature, "method": "greedy" if greedy else "sample",
                                 **result})
        after = model_digest(model)
        require(initial == after == report["models"][name]["model_sha256_after"]
                and original_file == sha(checkpoint_path), "oracle changed weights/checkpoint")
        require(torch.equal(rng, torch.get_rng_state()) and py_rng == random.getstate(),
                "oracle changed global RNG")
        require(not any(p.grad is not None or p.requires_grad for p in model.parameters())
                and not any(m.training for m in model.modules()), "oracle changed mode/gradients")
        model_checks[name] = {"before_sha256": initial, "after_sha256": after,
                              "checkpoint_sha256": original_file, "frozen_eval_gradients_absent": True,
                              "global_rng_unchanged": True, "checkpoint_unchanged": True}
    require(len(rows) == 16, "predeclared oracle transcript count")
    compare_transcripts(artifacts, cfg, report, rows)
    steps = [s for row in rows for s in row["steps"]]
    max_mass_error = max(abs(s["total_probability"] - 1) for s in steps)
    max_support_error = max(abs(s["allowed_probability"] - 1) for s in steps)
    return {"chapter": 27, "status": "PASS", "config_sha256": CONFIG_SHA256,
            "report_sha256": sha(artifacts / "ch27_report.json"),
            "rollout_sha256": sha(artifacts / "ch27_rollouts.jsonl"),
            "subset": {"groups": GROUPS, "record_ids": RECORD_IDS,
                       "models": MODELS, "sample_indices": SAMPLE_INDICES,
                       "policy": "first bilateral group in train/val declared before results"},
            "totals": {"transcripts": len(rows), "matched_transcripts": len(rows),
                       "direct_model_forwards": len(steps), "test_tokenizations": 0,
                       "test_model_evaluations": 0, "updates": 0},
            "precision": {"model_logits": "float32", "probabilities": "float64",
                          "mass_tolerance": MASS_TOL, "max_total_mass_error": max_mass_error,
                          "max_allowed_mass_error": max_support_error,
                          "max_pad_probability": max(s["pad_probability"] for s in steps),
                          "max_bos_probability": max(s["bos_probability"] for s in steps)},
            "model_checks": model_checks, "transcripts": rows,
            "limitations": "Numerical replay of a fixed subset, not all 480 outputs or proof of model accuracy."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = build_oracle(args.artifacts)
    output = args.output or args.artifacts / ORACLE
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n", encoding="utf-8")
    totals = result["totals"]
    print(f'PASS CH27 generation oracle: {totals["matched_transcripts"]}/{totals["transcripts"]} transcripts, '
          f'{totals["direct_model_forwards"]} direct FP32 forwards, BOS/PAD probability exactly zero.')
    print(f'Max probability mass error={result["precision"]["max_total_mass_error"]:.3g}; no test; '
          "model/file/RNG hashes unchanged.")
    print("SHA256", sha(output))


if __name__ == "__main__":
    main()
