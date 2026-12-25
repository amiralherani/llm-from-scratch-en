"""CH29: the paired comparison by prompt and bilingual group, without choosing a model.

This unit does not call the model, the tokenizer or the verifier. The input is generation records
checked with the CH27 contract. Here we detect missing coverage, missing pairs, and confusion
between the greedy sample size and the sampling sample size. It draws no statistical significance from eight prompts.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import random
from typing import Any, Iterable, Mapping, Sequence


REASONS = ("correct", "incorrect", "malformed", "invalid_utf8", "incomplete", "invalid_tokens")
STOP_REASONS = ("eos", "max_new_tokens", "context_limit")
SPLITS = ("train", "val", "test")
LANGUAGES = ("ar", "en")
DEFAULT_CONTRASTS = (
    ("base", "sft"), ("sft", "dpo"), ("sft", "bootstrap"), ("bootstrap", "grpo"),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validated_prompt_table(expected_prompts: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """Linking an ID to its split, language and problem group from a trusted table."""
    table: dict[str, dict[str, str]] = {}
    groups: dict[str, tuple[str, set[str]]] = {}
    for metadata in expected_prompts:
        _require(isinstance(metadata, Mapping), "prompt metadata must be a mapping")
        rid = metadata.get("id")
        split = metadata.get("split")
        language = metadata.get("language")
        gid = metadata.get("group_id")
        _require(type(rid) is str and bool(rid), "invalid prompt id")
        _require(type(gid) is str and bool(gid), "invalid prompt group")
        _require(type(split) is str and split in SPLITS, "invalid prompt split")
        _require(type(language) is str and language in LANGUAGES, "invalid prompt language")
        _require(rid not in table, f"duplicate prompt id {rid}")
        owner, members = groups.setdefault(gid, (split, set()))
        _require(owner == split, "prompt group crosses splits")
        _require(language not in members, "duplicate language in prompt group")
        members.add(language)
        table[rid] = {"id": rid, "group_id": gid, "split": split, "language": language}
    _require(bool(table), "no expected prompts")
    _require(all(members == set(LANGUAGES) for _, members in groups.values()),
             "each trusted arithmetic group must contain ar and en prompts")
    return table


def _validated_rows(
    rows: Iterable[Mapping[str, Any]], prompts: Mapping[str, Mapping[str, str]],
    names: Sequence[str], k: int,
) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    """Securing a full comparison grid, and matching seed numbers within a pair."""
    indexed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    seeds: dict[tuple[str, int], int] = {}
    for row in rows:
        _require(isinstance(row, Mapping), "rollout must be a mapping")
        name, rid = row.get("model"), row.get("id")
        idx, method = row.get("sample_index"), row.get("method")
        _require(type(name) is str and name in names, "unrecognized model")
        _require(type(rid) is str and rid in prompts, "unknown prompt id")
        _require(type(idx) is int and 0 <= idx <= k, "invalid sample index")
        _require(method == ("greedy" if idx == 0 else "sample"), "method/index mismatch")
        for field in ("split", "group_id", "language"):
            _require(row.get(field) == prompts[rid][field], f"prompt metadata mismatch: {field}")
        seed = row.get("seed")
        _require(type(seed) is int and 0 <= seed < 2**63, "invalid seed")
        _require(seeds.setdefault((rid, idx), seed) == seed, "paired seed mismatch")
        reward, reason, stop = row.get("reward"), row.get("reason"), row.get("stop_reason")
        _require(type(reward) is int and reward in (0, 1), "reward must be binary integer")
        _require(type(reason) is str and reason in REASONS, "unrecognized reason")
        _require(type(stop) is str and stop in STOP_REASONS, "unrecognized stop reason")
        _require((reward == 1) == (reason == "correct"), "reward/reason mismatch")
        if reason not in ("invalid_tokens", "malformed"):
            _require((stop == "eos") == (reason != "incomplete"), "completion/reason mismatch")
        generated = row.get("generated_ids")
        _require(type(generated) in (list, tuple), "generated_ids must be a sequence")
        _require(all(type(i) is int and i >= 0 for i in generated), "invalid generated id")
        key = (name, rid, idx)
        _require(key not in indexed, f"duplicate rollout {key}")
        indexed[key] = row
    # we drop no prompt and do not reweight the result when any attempt is missing.
    for name in names:
        for rid in prompts:
            for idx in range(k + 1):
                _require((name, rid, idx) in indexed, f"missing rollout {(name, rid, idx)}")
    return indexed


def _stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    _require(bool(rows), "empty denominator")
    reasons = dict.fromkeys(REASONS, 0)
    stops = dict.fromkeys(STOP_REASONS, 0)
    total_tokens = correct = 0
    for row in rows:
        reasons[row["reason"]] += 1
        stops[row["stop_reason"]] += 1
        total_tokens += len(row["generated_ids"])
        correct += row["reward"]
    n = len(rows)
    return {
        "total": n,
        "successes": correct,
        "mean_reward": correct / n,
        "reason_counts": reasons,
        "stop_counts": stops,
        "eos_count": stops["eos"],
        "truncated_count": n - stops["eos"],
        "generated_token_count": total_tokens,
        "mean_generated_tokens": total_tokens / n,
    }


def _model_summary(
    index: Mapping[tuple[str, str, int], Mapping[str, Any]],
    name: str, prompts: Sequence[Mapping[str, str]], k: int,
    *, include_detail: bool,
) -> dict[str, Any]:
    greedy: list[Mapping[str, Any]] = []
    sample: list[Mapping[str, Any]] = []
    prompt_stats = []
    for metadata in prompts:
        rid = metadata["id"]
        g = index[name, rid, 0]
        s = [index[name, rid, j] for j in range(1, k + 1)]
        greedy.append(g)
        sample.extend(s)
        n_correct = sum(row["reward"] for row in s)
        prompt_stats.append({
            "id": rid, "group_id": metadata["group_id"], "language": metadata["language"],
            "greedy_reward": g["reward"], "sample_successes": n_correct,
            "sample_count": k, "sample_mean_reward": n_correct / k,
            "pass_at_k": int(n_correct > 0),
        })
    observed = sum(row["pass_at_k"] for row in prompt_stats)
    summary: dict[str, Any] = {
        "prompt_count": len(prompts),
        "group_count": len({p["group_id"] for p in prompts}),
        "greedy": _stats(greedy),
        "sample": _stats(sample),
        "pass_at_k": {
            "success_prompts": observed, "total_prompts": len(prompts),
            "rate": observed / len(prompts), "k": k,
        },
    }
    if include_detail:
        summary["prompts"] = prompt_stats
        summary["languages"] = {
            lang: _model_summary(index, name, [p for p in prompts if p["language"] == lang],
                                 k, include_detail=False)
            for lang in LANGUAGES if any(p["language"] == lang for p in prompts)
        }
    return summary


# each pair: the group, the reward before and after (0/1), and whether the raw IDs match (optional).
Pair = tuple[str, int, int, bool | None]


def _paired_counts(pairs: Sequence[Pair]) -> dict[str, int]:
    return {
        "both_correct": sum(before == after == 1 for _, before, after, _ in pairs),
        "both_wrong": sum(before == after == 0 for _, before, after, _ in pairs),
        "improved": sum(before == 0 and after == 1 for _, before, after, _ in pairs),
        "regressed": sum(before == 1 and after == 0 for _, before, after, _ in pairs),
    }


def _cluster_bootstrap(
    pairs: Sequence[Pair], replicates: int, bootstrap_seed: int,
    contrast: str, split: str, mode: str,
) -> dict[str, Any]:
    """A descriptive interval by resampling whole problem groups (not a proof of significance)."""
    group: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for gid, before, after, _ in pairs:
        group[gid][0] += after - before
        group[gid][1] += 1
    clusters = [group[gid] for gid in sorted(group)]
    n = len(clusters)
    seed_key = f"{bootstrap_seed}|{contrast}|{split}|{mode}".encode("utf-8")
    derived_seed = int.from_bytes(sha256(seed_key).digest()[:8], "big")
    rng = random.Random(derived_seed)
    deltas = []
    for _ in range(replicates):
        net = total = 0
        # drawing G groups with replacement; keeping all the languages and samples of each group.
        for _ in range(n):
            d, count = clusters[rng.randrange(n)]
            net += d
            total += count
        deltas.append(net / total)
    deltas.sort()
    lo = (replicates * 25 + 999) // 1000 - 1
    hi = (replicates * 975 + 999) // 1000 - 1
    return {
        "method": "paired_bilingual_group_resampling",
        "replicates": replicates,
        "groups": n,
        "seed": derived_seed,
        "lower": deltas[lo],
        "upper": deltas[hi],
        "percentile_interval": [0.025, 0.975],
        "descriptive_only": True,
    }


def _paired_stats(
    pairs: Sequence[Pair], replicates: int, seed: int,
    contrast: str, split: str, mode: str,
) -> dict[str, Any]:
    n = len(pairs)
    _require(n > 0, "empty paired denominator")
    c = _paired_counts(pairs)
    summary = {
        "total": n, **c,
        "delta_rate": (c["improved"] - c["regressed"]) / n,
        "mean_reward_before": (c["both_correct"] + c["regressed"]) / n,
        "mean_reward_after": (c["both_correct"] + c["improved"]) / n,
        "cluster_bootstrap": _cluster_bootstrap(pairs, replicates, seed, contrast, split, mode),
    }
    if mode != "pass_at_k":
        same = sum(equal is True for _, _, _, equal in pairs)
        summary["same_generated_ids"] = same
        summary["different_generated_ids"] = n - same
    return summary


def _contrast_summary(
    index: Mapping[tuple[str, str, int], Mapping[str, Any]],
    old: str, new: str, prompts: Sequence[Mapping[str, str]],
    k: int, replicates: int, seed: int, split: str,
) -> dict[str, Any]:
    greedy: list[Pair] = []
    sample: list[Pair] = []
    passed: list[Pair] = []
    prompt_pairs = []
    for p in prompts:
        rid, gid = p["id"], p["group_id"]
        pairs: list[Pair] = []
        for i in range(k + 1):
            before, after = index[old, rid, i], index[new, rid, i]
            pairs.append((gid, before["reward"], after["reward"],
                          tuple(before["generated_ids"]) == tuple(after["generated_ids"])))
        g, s = pairs[0], pairs[1:]
        greedy.append(g)
        sample.extend(s)
        sc_before = sum(item[1] for item in s)
        sc_after = sum(item[2] for item in s)
        passed.append((gid, int(sc_before > 0), int(sc_after > 0), None))
        c = _paired_counts(s)
        prompt_pairs.append({
            "id": rid, "group_id": gid, "language": p["language"],
            "greedy_before": g[1], "greedy_after": g[2],
            "sample_successes_before": sc_before, "sample_successes_after": sc_after,
            "sample_delta_rate": (sc_after - sc_before) / k,
            **{"sample_" + name: count for name, count in c.items()},
            "sample_same_generated_ids": sum(item[3] is True for item in s),
            "pass_at_k_before": int(sc_before > 0),
            "pass_at_k_after": int(sc_after > 0),
        })
    contrast = f"{old}->{new}"
    return {
        mode: _paired_stats(pairs, replicates, seed, contrast, split, mode)
        for mode, pairs in (("greedy", greedy), ("sample", sample), ("pass_at_k", passed))
    } | {"prompts": prompt_pairs}


def summarize_comparison(
    rows: Iterable[Mapping[str, Any]], *,
    expected_prompts: Iterable[Mapping[str, Any]],
    model_names: Sequence[str], samples_per_prompt: int = 4,
    contrasts: Sequence[tuple[str, str]] | None = None,
    bootstrap_replicates: int = 2000, bootstrap_seed: int = 202629,
) -> dict[str, Any]:
    """Summarizing each split independently; it does not choose the best checkpoint or remove a failure.

    Passing expected_prompts from a trusted data contract is required. pass@k is defined here as
    observed (four given generations; at least one succeeded), not an estimator that infers
    likely performance at k from a larger number of samples. The paired comparison fixes the seed,
    but does not turn the generations for the same question into independent experimental units.
    """
    _require(type(samples_per_prompt) is int and samples_per_prompt > 0, "invalid samples_per_prompt")
    _require(type(bootstrap_replicates) is int and 1 <= bootstrap_replicates <= 100_000,
             "invalid bootstrap_replicates")
    _require(type(bootstrap_seed) is int and 0 <= bootstrap_seed < 2**63, "invalid bootstrap_seed")
    _require(not isinstance(model_names, str), "model_names must be a sequence of unique names")
    names = tuple(model_names)
    _require(bool(names) and all(type(n) is str and bool(n) and "->" not in n for n in names),
             "invalid model_names")
    _require(len(names) == len(set(names)), "duplicate model names")
    if contrasts is None:
        contrasts = tuple((a, b) for a, b in DEFAULT_CONTRASTS if a in names and b in names)
    validated_contrasts: list[tuple[str, str]] = []
    for pair in contrasts:
        _require(type(pair) in (tuple, list) and len(pair) == 2, "invalid contrast")
        old, new = pair
        _require(old in names and new in names and old != new, "invalid contrast model names")
        _require((old, new) not in validated_contrasts, "duplicate contrast")
        validated_contrasts.append((old, new))
    prompts = _validated_prompt_table(expected_prompts)
    index = _validated_rows(rows, prompts, names, samples_per_prompt)
    split_prompts = {
        split: [prompts[rid] for rid in sorted(prompts) if prompts[rid]["split"] == split]
        for split in SPLITS if any(p["split"] == split for p in prompts.values())
    }
    return {
        "models": {
            name: {
                split: _model_summary(index, name, ps, samples_per_prompt, include_detail=True)
                for split, ps in split_prompts.items()
            } for name in names
        },
        "paired": {
            f"{old}->{new}": {
                split: _contrast_summary(index, old, new, ps, samples_per_prompt,
                                         bootstrap_replicates, bootstrap_seed, split)
                for split, ps in split_prompts.items()
            } for old, new in validated_contrasts
        },
        "protocol": {
            "samples_per_prompt": samples_per_prompt,
            "bootstrap_replicates": bootstrap_replicates,
            "bootstrap_seed": bootstrap_seed,
            "pass_at_k_definition": "observed_any_correct_among_fixed_samples",
            "cluster_unit": "bilingual_problem_group_id",
            "model_selection": False,
            "split_pooling": False,
            "uncertainty": "descriptive_only_small_group_counts",
        },
    }
