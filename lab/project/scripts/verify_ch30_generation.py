"""CH30: a reference for probabilities and numeric generation independent of InferenceEngine.

We restore the weights through the CH29 gate; we compare the val sample fixed in advance with a direct
pass and with math.exp, sorted and math.fsum, without generate_chat/engine.
torch.multinomial is a shared primitive, and its distribution is built independently.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random

import torch

from run_ch29 import load_config as load_ch29_config, prepare_models
from arabic_llm.sampling import SamplingConfig, sample_token, token_distribution
from arabic_llm.sft_checkpoint import model_digest
from verify_ch27_generation import (
    independent_bpe, independent_prompt, independent_seed, require, sha,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/inference/ch30.json"
CONFIG_SHA256 = "abd492b557c47effa085d8760445b706a427783987d7f892a41aca204becd9ce"
PAD, BOS, EOS = 256, 257, 258
TOL = 1e-12


def independent_distribution(logits, temperature, top_k, top_p, pad=PAD, bos=BOS):
    """An independent scalar FP64 distribution, ordered by (value descending, ID ascending)."""
    values = [float(x) for x in logits]
    require(all(math.isfinite(x) for x in values), "nonfinite logits")
    ranked = sorted((i for i in range(len(values)) if i not in (pad, bos)),
                    key=lambda i: (-values[i], i))
    out = [0.0] * len(values)
    require(bool(ranked), "empty allowed support")
    if temperature == 0.0:
        out[ranked[0]] = 1.0
        return out
    if top_k is not None:
        ranked = ranked[:top_k]
    peak = values[ranked[0]]
    weights = []
    for i in ranked:
        delta = values[i] - peak
        scaled = (values[i] / temperature - peak / temperature
                  if temperature > 1.0 and not math.isfinite(delta)
                  else delta / temperature)
        weights.append(math.exp(scaled))
    mass = math.fsum(weights)
    for i, weight in zip(ranked, weights):
        out[i] = weight / mass

    if top_p < 1.0:
        # sorting the probability after the top-k normalization, not sorting the original distribution.
        ranked = sorted((i for i in ranked if out[i] > 0.0), key=lambda i: (-out[i], i))
        kept = []
        cumulative = 0.0
        for i in ranked:
            kept.append(i)
            cumulative += out[i]
            if cumulative >= top_p:
                break
        kept_mass = math.fsum(out[i] for i in kept)
        filtered = [0.0] * len(values)
        for i in kept:
            filtered[i] = out[i] / kept_mass
        out = filtered
    return out


def distribution_checks(logits, mode, pad=PAD, bos=BOS):
    t, k, p = mode["temperature"], mode["top_k"], mode["top_p"]
    expected = independent_distribution(logits.tolist(), t, k, p, pad, bos)
    expected_tensor = torch.tensor(expected, dtype=torch.float64)
    actual = token_distribution(logits, SamplingConfig(t, k, p), pad_id=pad, bos_id=bos)
    delta = float((actual - expected_tensor).abs().max().item())
    mass = math.fsum(expected)
    actual_mass = float(actual.sum().item())
    require(delta <= TOL, f"sampling probability deviation {delta}")
    require(torch.equal(actual > 0.0, expected_tensor > 0.0), "sampling support mismatch")
    require(all(math.isfinite(x) and x >= 0 for x in expected)
            and abs(mass - 1.0) <= TOL and abs(actual_mass - 1.0) <= TOL, "invalid mass")
    require(expected[pad] == expected[bos] == actual[pad].item() == actual[bos].item() == 0.0,
            "forbidden token probability")
    return expected_tensor, {
        "support_size": sum(x > 0.0 for x in expected),
        "max_abs_probability_delta": delta,
        "independent_probability_mass": mass, "sampler_probability_mass": actual_mass,
        "pad_probability": expected[pad], "bos_probability": expected[bos],
    }


def toy_fixtures():
    """The results of the hand-made closures are computed before the model's path, not from its outputs."""
    equal = [99., 100., 0., 0., 0., 0.]
    hand = [99., 100., math.log(4), math.log(3), math.log(2), 0.]
    fixtures = [
        ("greedy_mask_tie", equal, 0., 1, .1, [0., 0., 1., 0., 0., 0.]),
        ("top_k_tie", equal, 1., 2, 1., [0., 0., .5, .5, 0., 0.]),
        ("nucleus_exact_boundary", equal, 1., None, .5, [0., 0., .5, .5, 0., 0.]),
        ("nucleus_above_boundary", equal, 1., None, math.nextafter(.5, 1.), [0., 0., 1/3, 1/3, 1/3, 0.]),
        ("nucleus_crossing_include", hand, 1., None, .6, [0., 0., 4/7, 3/7, 0., 0.]),
        ("combined_top_k_first", hand, 1., 2, .5, [0., 0., 1., 0., 0., 0.]),
        ("combined_both", hand, 1., 2, .6, [0., 0., 4/7, 3/7, 0., 0.]),
        ("unfiltered", hand, 1., None, 1., [0., 0., .4, .3, .2, .1]),
        ("temperature_ratio", [99., 100., math.log(4), 0.], 2., None, 1., [0., 0., 2/3, 1/3]),
        ("extreme_cold", [99., 100., 5., -5.], 5e-324, None, .9, [0., 0., 1., 0.]),
    ]
    results = []
    for name, logits, t, k, p, manual in fixtures:
        mode = {"temperature": t, "top_k": k, "top_p": p}
        expected, diag = distribution_checks(torch.tensor(logits, dtype=torch.float64), mode, pad=0, bos=1)
        delta = max(abs(a-b) for a, b in zip(expected.tolist(), manual))
        require(delta <= TOL and [x > 0 for x in expected.tolist()] == [x > 0 for x in manual],
                f"hand fixture mismatch {name}")
        results.append({"name": name, **mode, "manual": manual,
                        "independent": expected.tolist(), "manual_max_delta": delta, **diag})
    return results


def build_oracle(artifacts):
    require(sha(CONFIG) == CONFIG_SHA256, "predeclared CH30 config changed")
    cfg = json.loads(CONFIG.read_bytes())
    for key, ref in cfg["references"].items():
        require(sha(ROOT / ref["path"]) == ref["sha256"], f"source hash: {key}")
    require(cfg["oracle"] == {
        "greedy_sample_index": 0,
        "group_rule": "first lexicographically sorted val group_id, both language records",
        "other_sample_index": 1,
        "transcripts": 12,
    } and cfg["split"] == "val" and cfg["threads"] == 1, "oracle predeclared protocol")
    report_path = artifacts / "ch30_report.json"
    report = json.loads(report_path.read_bytes())
    require(report["chapter"] == 30 and report["status"] == "PASS"
            and report["config_sha256"] == CONFIG_SHA256 and report["config"] == cfg,
            "primary report binding")
    raw_path = artifacts / "ch30_rollouts.jsonl"
    for file, meta in report["artifacts"].items():
        require(sha(artifacts / file) == meta["sha256"], f"primary artifact changed: {file}")
    rows = [json.loads(x) for x in raw_path.read_text(encoding="utf-8").splitlines()]
    key = lambda r: (r["mode"], r["id"], r["sample_index"])
    index = {key(r): r for r in rows}
    require(len(rows) == len(index) == cfg["budget"]["rollouts"]
            and all(r["model"] == "grpo" and r["split"] == "val" for r in rows),
            "primary coverage")

    prior_cfg = load_ch29_config()
    require(sha(ROOT / cfg["references"]["ch29_config"]["path"]) == cfg["references"]["ch29_config"]["sha256"]
            and prior_cfg["handoff"] == cfg["handoff"], "CH29 handoff")
    models, model_metadata, _ = prepare_models(prior_cfg)
    model = models["grpo"]
    require(torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == cfg["threads"]
            and not any(m.training for m in model.modules())
            and all(not p.requires_grad and p.grad is None and p.device.type == "cpu"
                    and p.dtype == torch.float32 for p in model.parameters()), "frozen model contract")
    before, tensor_rng, py_rng = model_digest(model), torch.get_rng_state().clone(), random.getstate()
    ckpt = ROOT / cfg["references"]["grpo_checkpoint"]["path"]
    ckpt_before = sha(ckpt)
    require(before == cfg["model_sha256"] == model_metadata["grpo"]["model_sha256_before"]
            == report["model"]["model_sha256_before"] == report["model"]["model_sha256_after"]
            and ckpt_before == report["model"]["checkpoint_sha256"], "primary model lineage")
    val_path = ROOT / cfg["references"]["rlvr_val"]["path"]
    records = [json.loads(x) for x in val_path.read_text(encoding="utf-8").splitlines()]
    require(len(records) == len({r["id"] for r in records}) == cfg["prompt_count"], "val coverage")
    group = min(r["group_id"] for r in records)
    subset = sorted((r for r in records if r["group_id"] == group), key=lambda r: r["id"])
    require(len(subset) == 2 and {r["language"] for r in subset} == {"ar", "en"}, "bilingual group")
    expected_keys = {(m["name"], r["id"], i) for m in cfg["modes"]
                     for r in records for i in m["sample_indices"]}
    require(set(index) == expected_keys, "all mode/val/seed coverage")
    ranks, token_bytes = independent_bpe(ROOT / cfg["references"]["tokenizer"]["path"])

    fixtures = toy_fixtures()
    transcripts = []
    for row in subset:
        prompt = independent_prompt(row["messages"], ranks)
        require(len(prompt) + cfg["max_new_tokens"] <= cfg["model"]["context_length"], "prefix budget")
        for mode in cfg["modes"]:
            i = cfg["oracle"]["greedy_sample_index"] if mode["name"] == "greedy" else cfg["oracle"]["other_sample_index"]
            require(i in mode["sample_indices"], "oracle sample must be in mode")
            seed = independent_seed(cfg, row["id"], i)
            reference_rng = torch.Generator(device="cpu").manual_seed(seed)
            sampler_rng = torch.Generator(device="cpu").manual_seed(seed)
            config = SamplingConfig(mode["temperature"], mode["top_k"], mode["top_p"])
            ids, new, steps, work = list(prompt), [], [], 0
            for _ in range(min(cfg["max_new_tokens"], cfg["model"]["context_length"]-len(ids))):
                x = torch.tensor([ids], dtype=torch.long)
                positions = torch.arange(x.shape[1], dtype=torch.long).unsqueeze(0)
                with torch.inference_mode():
                    logits = model(x, segment_ids=torch.zeros_like(x), position_ids=positions,
                                   valid_mask=torch.ones_like(x, dtype=torch.bool))
                    require(logits.dtype == torch.float32 and logits.device.type == "cpu"
                            and logits.shape == (1, len(ids), cfg["model"]["vocab_size"]), "direct logits geometry")
                    last = logits[0,-1]
                    probabilities, diag = distribution_checks(last, mode)
                    chosen = (int(probabilities.argmax().item()) if config.temperature == 0.0
                              else int(torch.multinomial(probabilities, 1, generator=reference_rng).item()))
                    actual = sample_token(last, config, generator=sampler_rng)
                require(chosen == actual and torch.equal(reference_rng.get_state(), sampler_rng.get_state()),
                        "independent vs sampler token/RNG mismatch")
                work += len(ids)
                steps.append({"prefix_length": len(ids), "logits_shape": list(logits.shape),
                              "chosen_id": chosen, "chosen_probability": probabilities[chosen].item(), **diag})
                new.append(chosen)
                ids.append(chosen)
                if chosen == EOS:
                    break
            stop = ("eos" if new and new[-1] == EOS else "context_limit"
                    if len(ids) == cfg["model"]["context_length"] else "max_new_tokens")
            raw_ids = new[:-1] if stop == "eos" else new
            require(all(x in token_bytes for x in raw_ids), "ordinary output ids")
            raw = b"".join(token_bytes[x] for x in raw_ids)
            try:
                text = raw.decode("utf-8", errors="strict")
                utf8_valid = True
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
                utf8_valid = False
            result = {
                "model":"grpo", "split":"val", "id":row["id"], "group_id":row["group_id"],
                "language":row["language"], "sample_index":i, "seed":seed,
                "method":"greedy" if i == 0 else "sample", "mode":mode["name"],
                "temperature":mode["temperature"], "top_k":mode["top_k"], "top_p":mode["top_p"],
                "prompt_ids":prompt, "generated_ids":new, "stop_reason":stop,
                "text":text, "utf8_valid":utf8_valid, "forward_calls":len(steps),
                "forward_token_positions":work,
            }
            old = index[key(result)]
            for field, value in result.items():
                require(value == old[field], f"direct transcript mismatch {key(result)} {field}")
            require(work == len(new)*len(prompt)+len(new)*(len(new)-1)//2, "direct work count")
            transcripts.append({**result, "raw_completion_hex":raw.hex(), "steps":steps,
                                "matches_ch30_rollout":True})

    require(len(transcripts) == cfg["oracle"]["transcripts"], "direct transcript count")
    require(model_digest(model) == before and sha(ckpt) == ckpt_before
            and torch.equal(torch.get_rng_state(), tensor_rng) and random.getstate() == py_rng
            and not any(m.training for m in model.modules())
            and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "model, file, mode, gradients or global RNG changed")
    steps = [s for x in transcripts for s in x["steps"]]
    return {
        "chapter":30, "status":"PASS", "config_sha256":CONFIG_SHA256,
        "primary_report_sha256":sha(report_path), "primary_rollouts_sha256":sha(raw_path),
        "subset":cfg["oracle"], "selected_record_ids":[r["id"] for r in subset],
        "totals":{"transcripts":len(transcripts), "matched_transcripts":len(transcripts),
                  "direct_model_forwards":len(steps), "forward_token_positions":sum(s["prefix_length"] for s in steps),
                  "toy_fixtures":len(fixtures), "updates":0},
        "precision":{"model_logits":"float32", "probabilities":"float64", "absolute_tolerance":TOL,
                     "max_abs_probability_delta":max(s["max_abs_probability_delta"] for s in steps),
                     "max_independent_mass_error":max(abs(s["independent_probability_mass"]-1) for s in steps),
                     "max_sampler_mass_error":max(abs(s["sampler_probability_mass"]-1) for s in steps),
                     "max_pad_probability":max(s["pad_probability"] for s in steps),
                     "max_bos_probability":max(s["bos_probability"] for s in steps)},
        "model":{"model_sha256_before":before, "model_sha256_after":model_digest(model),
                 "checkpoint_sha256":ckpt_before, "global_rng_unchanged":True, "gradients_absent":True},
        "toy_fixtures":fixtures, "transcripts":transcripts,
        "scope":"Independent stdlib distribution, direct FP32 model forward, and shared CPU torch.multinomial primitive on predeclared val subset. Not all 168 rollouts, no test generation or tuning, no latency measurement.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ROOT/"artifacts")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = args.output or args.artifacts/"ch30_generation_oracle.json"
    result = build_oracle(args.artifacts)
    output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n", encoding="utf-8")
    t = result["totals"]
    print(f"PASS CH30: {t['matched_transcripts']}/{t['transcripts']} direct transcripts, {t['direct_model_forwards']} direct forwards, {t['toy_fixtures']} hand fixtures; BOS/PAD exactly zero.")
    print("maximum probability delta:",result["precision"]["max_abs_probability_delta"])
    print("SHA-256",sha(output))


if __name__ == "__main__":
    main()
