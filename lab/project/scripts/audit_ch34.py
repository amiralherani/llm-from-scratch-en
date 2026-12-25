"""CH34: an independent auditor with the standard library: no PyTorch, no engine and no project metrics.

It re-tokenizes the data from the pinned BPE rules and decodes the generated IDs, and recomputes
the coverage, the scores and the NLL from each target's values, the counters, the CSV and the verbal leak guard.
It does not recompute the logits or prove the engine ran from the notebook alone; that test is separate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import unicodedata
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/evaluation/ch34.json"
CONFIG_SHA = "0c1a4a9ec89dec18fccec2f86a1017be895825ff257a215f9692d47640b30689"
MODELS = ("base", "sft", "dpo", "grpo", "int8", "int4")
OUTCOMES = ("correct", "incorrect", "invalid", "incomplete", "failed", "timeout", "missing")
PAD, BOS, EOS = 256, 257, 258
PROMPT_SYSTEM = {("ar", "integer"): ar("audit_ch34_26"),
                 ("en", "integer"): "Return only the integer.",
                 ("ar", "choice"): ar("audit_ch34_28"),
                 ("en", "choice"): "Write only A or B."}
TASK_COUNTERS = ("forward_calls", "forward_token_positions", "prefill_calls", "decode_calls",
                 "prefill_token_positions", "decode_token_positions", "peak_cache_bytes")
TASK_FIELDS = {"model_name", "id", "group_id", "language", "answer_kind", "category", "expected",
               "sample_index", "seed", "prompt_ids", "status", "error", "error_type", "output_text",
               "output_ids", "stop_reason", "utf8_valid", "outcome", "score", "normalized_output",
               *TASK_COUNTERS}
TEXT_FIELDS = {"model_name", "id", "group_id", "language", "text_ids", "status", "error",
               "error_type", "token_nll", "target_count", "content_target_count", "sum_nll",
               "content_sum_nll", "utf8_bytes", "forward_calls", "forward_token_positions"}
NLL_FIELDS = ("target_count", "sum_nll", "mean_nll", "perplexity", "perplexity_overflow",
              "content_target_count", "content_sum_nll", "utf8_bytes", "bits_per_byte",
              "bits_per_byte_overflow")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def equal(actual, expected, label):
    # JSON canonical comparison distinguishes bool/int and int/float.
    require(canonical(actual) == canonical(expected), label + ": mismatch")


def strict_json(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            require(k not in d, "duplicate JSON key")
            d[k] = v
        return d
    def bad(constant):
        raise ValueError("nonfinite JSON constant: " + constant)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def load(path):
    return strict_json(path.read_bytes())


def jsonl(path):
    raw = path.read_bytes().decode("utf-8", "strict")
    require(raw.endswith("\n") and raw.strip(), "nonempty final-newline JSONL")
    lines = raw[:-1].split("\n")
    require(all(line and line == line.strip() for line in lines), "blank JSONL row")
    return [strict_json(line) for line in lines]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def meta(path):
    return {"filename": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def confined(root, relative):
    p = root / relative
    require(p.resolve().is_relative_to(root.resolve()), "unsafe manifest path")
    return p


def check_config(root, report):
    eqpath = confined(root, CONFIG)
    equal(digest(eqpath), CONFIG_SHA, "predeclared CH34 protocol hash")
    cfg = load(eqpath)
    equal(report["config_sha256"], CONFIG_SHA, "report config hash")
    equal(report["config"], cfg, "report config")
    equal(cfg["models"], list(MODELS), "frozen model order")
    equal(cfg["budget"], {"task_records": 24, "text_records": 8, "task_runs": 144,
                         "passage_runs": 48, "model_updates": 0,
                         "historical_test_forwards": 0}, "frozen budget")
    equal(cfg["model"], {"context_length": 128, "dtype_bytes": 4, "head_dim": 16,
                         "n_kv_heads": 2, "n_layers": 2, "n_q_heads": 4,
                         "parameters": 147776, "vocab_size": 768}, "frozen geometry")
    refs = {}
    for name, ref in cfg["references"].items():
        source = confined(root, ref["path"])
        equal(digest(source), ref["sha256"], "reference " + name)
        refs[name] = source
    return cfg, refs


def check_model_lineage(cfg, refs, report):
    old, quant = load(refs["ch29_report"]), load(refs["ch32_report"])
    equal(old["status"], "PASS", "CH29 state")
    equal(quant["status"], "PASS", "CH32 state")
    equal(setify(report["models"]), sorted(MODELS), "reported model inventory")
    checked = {}
    for name in MODELS:
        observed = report["models"][name]
        ref = cfg["references"][name + "_checkpoint"]
        ckpt = refs[name + "_checkpoint"]
        for key, want in (("checkpoint_path", ref["path"]), ("checkpoint_sha256", digest(ckpt)),
                          ("checkpoint_bytes", ckpt.stat().st_size),
                          ("model_sha256_before", cfg["model_sha256"][name]),
                          ("model_sha256_after", cfg["model_sha256"][name]),
                          ("parameter_count", cfg["model"]["parameters"]),
                          ("runtime_parameter_bytes", cfg["model"]["parameters"] * 4),
                          ("runtime_dtype", "float32"), ("frozen", True), ("eval_mode", True)):
            equal(observed[key], want, name + " " + key)
        if name in MODELS[:4]:
            source = old["models"][name]
            equal(observed["weight_representation"], "fp32", "floating representation")
            for key in ("binding", "source_report_sha256", "checkpoint_path", "checkpoint_sha256",
                        "checkpoint_bytes", "model_sha256_before", "model_sha256_after"):
                equal(observed[key], source[key], "historical " + name + " " + key)
        else:
            source = quant["variants"][name]
            equal(observed["weight_representation"], name + "_group32_dequantized", "quantized representation")
            equal(observed["source_report_sha256"], digest(refs["ch32_report"]), "quantized source")
            equal(observed["quantized_metadata"], source["metadata"], "quantized metadata")
            equal(meta(ckpt), source["checkpoint"], "quantized raw file")
            equal(source["metadata"]["source_model_sha256"], cfg["model_sha256"]["grpo"],
                  "quantized base lineage")
        checked[name] = {"checkpoint_sha256": digest(ckpt), "checkpoint_bytes": ckpt.stat().st_size,
                         "bound_model_sha256": cfg["model_sha256"][name]}
    return checked


def setify(mapping):
    return sorted(mapping.keys())


def read_data(root, refs, report):
    manifest = load(refs["dataset_manifest"])
    equal(manifest["frozen_before_generation"], True, "manifest frozen")
    equal(manifest["split"], "heldout_ch34", "heldout split")
    equal(manifest["counts"], {"tasks": 24, "task_groups": 12, "texts": 8, "text_groups": 4},
          "manifest counts")
    for k in ("files", "prior_sources"):
        for filename, hash_ in manifest[k].items():
            equal(digest(confined(root, filename)), hash_, "manifest file " + filename)
    tasks = jsonl(root / "data/ch34/tasks.jsonl")
    texts = jsonl(root / "data/ch34/texts.jsonl")
    equal([len(tasks), len(texts), len({r["id"] for r in tasks + texts})], [24, 8, 32],
          "independent record count")
    # independent of the declared expected: the four operations computed and the eight choices
    # we reviewed them directly from the frozen text (place/time/color/person, then four synthetic distractors).
    choice_gold = ["A", "B", "A", "B", "A", "B", "A", "B"]
    arithmetic = [lambda a, b: a+b, lambda a, b: a-b,
                  lambda a, b: a*b, lambda a, b: a//b]
    groups = defaultdict(list)
    for r in tasks:
        idx = int(r["group_id"].split("-")[-1])
        equal(r["category"], ("math" if idx <= 4 else "reading" if idx <= 8 else "boundary"),
              "task category")
        if idx <= 4:
            vals = [int(s) for s in re.findall(r"[0-9]+", r["prompt"])]
            require(len(vals) == 2 and (idx != 4 or vals[1] and vals[0] % vals[1] == 0),
                    "arithmetic prompt operands")
            gold = str(arithmetic[idx-1](*vals))
            equal(r["answer_kind"], "integer", "math kind")
        else:
            require(r["prompt"].count("A:") == r["prompt"].count("B:") == 1, "choice options")
            gold = choice_gold[idx-5]
            equal(r["answer_kind"], "choice", "choice kind")
        equal(r["expected"], gold, "independent gold " + r["id"])
        groups[r["group_id"]].append((r["language"], r["expected"]))
    equal(len(groups), 12, "task groups")
    for members in groups.values():
        equal(sorted(lang for lang, _ in members), ["ar", "en"], "bilingual task")
        equal(len({y for _, y in members}), 1, "same group gold")
    text_groups = defaultdict(list)
    for r in texts:
        text_groups[r["group_id"]].append(r["language"])
    equal(len(text_groups), 4, "text groups")
    for langs in text_groups.values():
        equal(sorted(langs), ["ar", "en"], "bilingual text")
    equal(report["data"]["manifest_sha256"], digest(refs["dataset_manifest"]), "report manifest")
    equal([report["data"]["task_count"], report["data"]["text_count"]], [24, 8], "reported counts")
    return tasks, texts, manifest


def overlap_audit(root, tasks, texts, manifest, observed):
    """We read only the request texts, not the historical answers or the model."""
    def norm(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    def grams(text):
        chars = [c for c in unicodedata.normalize("NFKD", norm(text))
                 if not unicodedata.category(c).startswith("M") and c != "\u0640"]
        s = " ".join("".join(c if c.isalnum() else " " for c in chars).split())
        return {s[i:i+3] for i in range(len(s)-2)} if len(s) >= 3 else ({s} if s else set())
    def similarity(a, b):
        union_len = len(a | b)
        return len(a & b)/union_len if union_len else 0.0
    prior = []
    counts = {}
    for filename in sorted(manifest["prior_sources"]):
        units = []
        for r in jsonl(confined(root, filename)):
            if "text" in r:
                units.append(r["text"])
            else:
                user = [m["content"] for m in r.get("messages", r.get("prompt"))
                        if m["role"] == "user"]
                require(user, "historical user request exists")
                units.extend(user)
                if len(user) > 1:
                    units.append(" ".join(user))
        counts[filename] = len(units)
        prior.extend((norm(s), grams(s)) for s in units)
    current = [(r["group_id"], norm(r.get("prompt", r.get("text"))),
                grams(r.get("prompt", r.get("text")))) for r in tasks + texts]
    prior_max, internal_max, np, ni = 0.0, 0.0, 0, 0
    for i, (group, normal, gs) in enumerate(current):
        for normal2, gs2 in prior:
            score = similarity(gs, gs2)
            require(normal != normal2 and score < 0.65, "contaminated prior text")
            prior_max = max(prior_max, score)
            np += 1
        for group2, normal2, gs2 in current[i+1:]:
            if group2 == group:
                continue
            score = similarity(gs, gs2)
            require(normal != normal2 and score < 0.65, "contaminated internal group")
            internal_max = max(internal_max, score)
            ni += 1
    computed = {"status": "PASS", "candidate_rows": len(current), "prior_files": len(counts),
                "prior_source_units_by_file": counts, "prior_source_units": len(prior),
                "prior_comparisons": np, "heldout_other_group_comparisons": ni,
                "max_prior_trigram_jaccard": prior_max,
                "max_heldout_other_group_trigram_jaccard": internal_max,
                "exact_hits": [], "near_hits": [], "threshold": 0.65}
    equal({k: observed[k] for k in computed}, computed, "independent overlap audit")
    return computed


class RawBPE:
    """An equivalent implementation that scans the list of merge rules, without importing the project's tokenizer."""
    def __init__(self, payload):
        equal(payload["special_tokens"], {"pad": PAD, "bos": BOS, "eos": EOS}, "special IDs")
        self.rules = {tuple(pair): i+259 for i, pair in enumerate(payload["merges"])}
        require(len(self.rules) == len(payload["merges"]), "duplicate merge rule")
        self.vocab = {i: bytes([i]) for i in range(256)}
        for pair, merged in self.rules.items():
            require(all(i in self.vocab for i in pair), "invalid merge ancestry")
            self.vocab[merged] = self.vocab[pair[0]] + self.vocab[pair[1]]
        equal(len(self.vocab)+3, payload["vocab_size"], "vocabulary width")

    def encode(self, text):
        seq = list(text.encode("utf-8", "strict"))
        while len(seq) > 1:
            candidate = min((self.rules[p] for p in zip(seq, seq[1:]) if p in self.rules),
                            default=None)
            if candidate is None:
                break
            result, i = [], 0
            while i < len(seq):
                if i+1 < len(seq) and self.rules.get((seq[i], seq[i+1])) == candidate:
                    result.append(candidate)
                    i += 2
                else:
                    result.append(seq[i])
                    i += 1
            seq = result
        return seq

    def decode(self, ids):
        raw = b"".join(self.vocab[i] for i in ids if i not in (PAD, BOS, EOS))
        try:
            return raw.decode("utf-8", "strict"), True
        except UnicodeDecodeError:
            return raw.decode("utf-8", "replace"), False


def reencode_plans(bpe, tasks, texts, cfg, report):
    prompts = {}
    for r in tasks:
        system = PROMPT_SYSTEM[r["language"], r["answer_kind"]]
        p = [BOS] + bpe.encode("[system]\n") + bpe.encode(system) + [EOS]
        p += bpe.encode("[user]\n") + bpe.encode(r["prompt"]) + [EOS]
        p += bpe.encode("[assistant]\n")
        require(len(p) + cfg["generation"]["max_new_tokens"] <= cfg["model"]["context_length"],
                "full prompt budget")
        prompts[r["id"]] = p
    passages = {r["id"]: [BOS, *bpe.encode(r["text"]), EOS] for r in texts}
    plan = {"prompt_ids": prompts, "text_ids": passages}
    equal(plan, report["data"]["token_plan"], "independent token plan")
    equal(sha256(canonical(plan)).hexdigest(), cfg["token_plan_sha256"], "token plan hash")
    equal(report["data"]["token_plan_sha256"], cfg["token_plan_sha256"], "reported plan hash")
    return prompts, passages


def normalized_answer(text, kind):
    # whole expressions; we extract no digit or letter from the middle of an answer.
    if type(text) is not str or not (1 <= len(text.encode("utf-8", "strict")) <= 64):
        return None
    cleaned = unicodedata.normalize("NFC", text.strip(" \r\n\t"))
    if kind == "choice":
        return cleaned.upper() if re.fullmatch("[AaBb]", cleaned) else None
    for digits in ("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"):
        if re.fullmatch(f"(?:{digits[0]}|-?[{digits[1:]}][{digits}]*)", cleaned):
            return cleaned.translate(str.maketrans(digits, "0123456789"))
    return None


def check_task_rows(rows, tasks, prompts, cfg, bpe):
    expected_keys = [(name, r["id"]) for name in MODELS for r in tasks]
    equal([(r["model_name"], r["id"]) for r in rows], expected_keys, "exact task inventory/order")
    table = {r["id"]: r for r in tasks}
    geometry = cfg["model"]
    stride = 2*geometry["n_layers"]*geometry["n_kv_heads"]*geometry["head_dim"]*geometry["dtype_bytes"]
    checked = []
    for r in rows:
        equal(sorted(r), sorted(TASK_FIELDS), "task row fields")
        source = table[r["id"]]
        for k in ("group_id", "language", "category", "answer_kind", "expected"):
            equal(r[k], source[k], "task row reference metadata")
        equal(r["sample_index"], 0, "greedy slot")
        seed = int(sha256(f'{cfg["seed"]}|{r["id"]}|0'.encode()).hexdigest()[:16],16) % (1<<63)
        equal(r["seed"], seed, "paired seed")
        p = prompts[r["id"]]
        equal(r["prompt_ids"], p, "task prompt IDs")
        normalized = None
        if r["status"] in ("failed", "timeout"):
            require(type(r["error_type"]) is str and type(r["error"]) is str, "error task evidence")
            for k in ("stop_reason", "output_ids", "output_text", "utf8_valid", *TASK_COUNTERS):
                equal(r[k], None, "failed task cannot report fabricated value")
            outcome = r["status"]
        else:
            ids = r["output_ids"]
            require(type(ids) is list and 1 <= len(ids) <= cfg["generation"]["max_new_tokens"],
                    "bounded generated IDs")
            require(all(type(i) is int and (i in bpe.vocab or i == EOS) for i in ids)
                    and EOS not in ids[:-1], "legal generation IDs and terminal EOS")
            n, total = len(ids), len(p) + len(ids)
            require(total <= geometry["context_length"], "generation context")
            stop = ("eos" if ids[-1] == EOS else "context_limit" if total == geometry["context_length"]
                    else "max_new_tokens")
            require(stop != "max_new_tokens" or n == cfg["generation"]["max_new_tokens"],
                    "budget exhaustion")
            text, utf8 = bpe.decode(ids)
            status = "invalid" if not utf8 else "completed" if stop == "eos" else "incomplete"
            equal([r[k] for k in ("status", "stop_reason", "output_text", "utf8_valid")],
                  [status, stop, text, utf8], "independent decoded generation")
            equal([r["error"], r["error_type"]], [None, None], "successful engine call")
            want = (n, len(p)+n-1, 1, n-1, len(p), n-1, (len(p)+n-1)*stride)
            equal([r[k] for k in TASK_COUNTERS], list(want), "cache work counts")
            if status == "completed":
                normalized = normalized_answer(text, source["answer_kind"])
                outcome = ("invalid" if normalized is None else "correct" if normalized == source["expected"]
                           else "incorrect")
            else:
                outcome = status
        score = int(outcome == "correct")
        equal([r["normalized_output"], r["outcome"], r["score"]], [normalized, outcome, score],
              "independent task score")
        checked.append({**r, "normalized_output": normalized, "outcome": outcome, "score": score})
    return checked


def check_text_rows(rows, texts, plans, cfg, bpe):
    equal([(r["model_name"], r["id"]) for r in rows],
          [(name, r["id"]) for name in MODELS for r in texts], "exact passage inventory/order")
    source = {r["id"]: r for r in texts}
    checked = []
    for r in rows:
        equal(sorted(r), sorted(TEXT_FIELDS), "passage fields")
        t = source[r["id"]]
        equal([r["group_id"], r["language"]], [t["group_id"], t["language"]], "passage provenance")
        ids = plans[r["id"]]
        equal(r["text_ids"], ids, "passage IDs")
        equal(bpe.decode(ids), (t["text"], True), "passage strict decode")
        if r["status"] in ("failed", "timeout"):
            require(type(r["error_type"]) is str and type(r["error"]) is str, "passage error")
            for k in TEXT_FIELDS - {"model_name", "id", "group_id", "language", "text_ids",
                                     "status", "error", "error_type"}:
                equal(r[k], None, "failed passage cannot report partial success")
        else:
            equal(r["status"], "completed", "completed passage")
            equal([r["error"], r["error_type"]], [None, None], "passage error flags")
            n, context = len(ids)-1, cfg["model"]["context_length"]
            values = r["token_nll"]
            require(type(values) is list and len(values) == n and all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values),
                    "finite per-target NLL including EOS")
            first = min(n, context)
            calls = 1 + n-first
            positions = first + (calls-1)*context
            expected = [n, n-1, math.fsum(values), math.fsum(values[:-1]),
                        len(t["text"].encode("utf-8")), calls, positions]
            equal([r[k] for k in ("target_count", "content_target_count", "sum_nll",
                                  "content_sum_nll", "utf8_bytes", "forward_calls",
                                  "forward_token_positions")], expected, "passage NLL and work")
        checked.append(r)
    return checked


def task_counts(rows):
    n = len(rows)
    outcomes = Counter(r["outcome"] for r in rows)
    stops = Counter(r["stop_reason"] for r in rows if r["stop_reason"] is not None)
    valid = sum(outcomes[k] for k in ("correct", "incorrect"))
    return {"expected": n, "observed": n, "coverage": 1.0, "completed_valid": valid,
            "valid_coverage": valid/n, "engine_completed": sum(r["status"] == "completed" for r in rows),
            "accuracy": outcomes["correct"]/n,
            **{k: outcomes[k] for k in OUTCOMES}, "stop_reasons": dict(stops),
            "no_stop_reason": n-sum(stops.values())}


def lm_counts(rows, plans, source):
    n = len(rows)
    statuses = Counter(r["status"] for r in rows)
    completed = [r for r in rows if r["status"] == "completed"]
    aggregate = None
    if completed:
        nll = math.fsum(r["sum_nll"] for r in completed)
        content_nll = math.fsum(r["content_sum_nll"] for r in completed)
        tokens = sum(r["target_count"] for r in completed)
        content_tokens = sum(r["content_target_count"] for r in completed)
        b = sum(r["utf8_bytes"] for r in completed)
        mean = nll/tokens
        try:
            ppl = math.exp(mean)
        except OverflowError:
            ppl = None
        bpb = content_nll/b/math.log(2)
        if not math.isfinite(bpb):
            bpb = None
        aggregate = {"target_count": tokens, "sum_nll": nll, "mean_nll": mean,
                     "perplexity": ppl, "perplexity_overflow": ppl is None,
                     "content_target_count": content_tokens, "content_sum_nll": content_nll,
                     "utf8_bytes": b, "bits_per_byte": bpb, "bits_per_byte_overflow": bpb is None}
    return {"expected": n, "observed": n, "coverage": 1.0, "completed_valid": len(completed),
            "valid_coverage": len(completed)/n,
            **{k: statuses[k] for k in ("missing", "failed", "timeout", "invalid", "incomplete")},
            "expected_target_count": sum(len(plans[r["id"]])-1 for r in rows),
            "observed_target_count": sum(r["target_count"] for r in completed),
            "expected_utf8_bytes": sum(len(source[r["id"]]["text"].encode("utf-8")) for r in rows),
            "complete_denominator": len(completed) == n,
            **(aggregate if len(completed) == n else dict.fromkeys(NLL_FIELDS)),
            "observed_subset": aggregate}


def partition(rows, field, summarize):
    return {str(k): summarize([r for r in rows if r[field] == k])
            for k in sorted({r[field] for r in rows})}


def paired_counts(old, new, replicates, seed):
    # the cells and the alignment are known from the inventory check; the correlation is computed on group_id.
    old, new = sorted(old, key=lambda r:r["id"]), sorted(new, key=lambda r:r["id"])
    equal([r["id"] for r in old], [r["id"] for r in new], "paired IDs")
    pair_count = Counter((r["score"], s["score"]) for r, s in zip(old, new))
    clusters = defaultdict(list)
    for r, s in zip(old, new):
        clusters[r["group_id"]].append(s["score"]-r["score"])
    keys = sorted(clusters)
    cluster_sums = [sum(clusters[g]) for g in keys]
    widths = [len(clusters[g]) for g in keys]
    ng = len(keys)
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        # independently draw one uniform category for each group slot
        picks = [int(rng.random()*ng) for _ in keys]
        values.append(sum(cluster_sums[i] for i in picks)/sum(widths[i] for i in picks))
    values.sort()
    return {"expected": len(old), "both_wrong": pair_count[0, 0], "both_correct": pair_count[1, 1],
            "improved": pair_count[0, 1], "regressed": pair_count[1, 0],
            "delta_accuracy": (pair_count[0, 1]-pair_count[1, 0])/len(old),
            "bootstrap": {"unit": "bilingual_group", "groups": ng, "replicates": replicates,
                          "seed": seed, "lower": values[math.floor(.025*(replicates-1))],
                          "upper": values[math.ceil(.975*(replicates-1))],
                          "percentiles": [.025, .975], "descriptive_only": True}}


def summaries_and_csv(artifacts, report, cfg, task_rows, text_rows, plans, texts):
    by_model = {name: [r for r in task_rows if r["model_name"] == name] for name in MODELS}
    observed_methods = report["tasks"]["methods"]
    observed_lm = report["language_model"]["methods"]
    source = {r["id"]: r for r in texts}
    text_summary = lambda rows: lm_counts(rows, plans, source)
    csv_rows = []
    slots = []
    for name in MODELS:
        rows = by_model[name]
        groups = partition(rows, "group_id", task_counts)
        task_summary = {"overall": task_counts(rows), "by_language": partition(rows,"language",task_counts),
                        "by_category":partition(rows,"category",task_counts), "by_group":groups,
                        "by_sample_index": partition(rows, "sample_index", task_counts),
                        "expected_groups": len(groups),
                        "groups_all_slots_correct": sum(x["accuracy"] == 1.0 for x in groups.values())}
        equal(observed_methods[name], task_summary, "task report buckets "+name)
        for r in sorted(rows, key=lambda r:r["id"]):
            slots.append({k:r[k] for k in ("model_name", "id", "group_id", "language", "category",
                         "sample_index", "outcome", "score", "normalized_output", "status",
                         "stop_reason", "seed")})
        passages = [r for r in text_rows if r["model_name"] == name]
        lm = {"overall": text_summary(passages), "by_language": partition(passages,"language",text_summary),
              "by_group": partition(passages,"group_id",text_summary)}
        equal(observed_lm[name], lm, "LM report buckets " + name)
        for lang in ("all", "ar", "en"):
            t = task_summary["overall"] if lang == "all" else task_summary["by_language"][lang]
            l = lm["overall"] if lang == "all" else lm["by_language"][lang]
            csv_rows.append({"model": name, "language": lang, "tasks_expected": t["expected"],
                             "tasks_observed": t["observed"], "tasks_correct": t["correct"],
                             "task_accuracy": t["accuracy"], "tasks_invalid": t["invalid"],
                             "tasks_incomplete": t["incomplete"], "tasks_failed": t["failed"],
                             "tasks_timeout": t["timeout"], "tasks_missing": t["missing"],
                             "passages_expected": l["expected"], "passages_observed": l["observed"],
                             "passages_completed": l["completed_valid"],
                             "target_count": l["expected_target_count"], "mean_nll": l["mean_nll"],
                             "perplexity": l["perplexity"], "content_bpb": l["bits_per_byte"]})
    equal(report["tasks"]["slot_outcomes"], slots, "task slots independently reconstructed")
    pairs = {}
    for a, b in cfg["contrasts"]:
        options = (cfg["metrics"]["bootstrap_replicates"], cfg["metrics"]["bootstrap_seed"])
        pairs[a+"->"+b] = {**paired_counts(by_model[a],by_model[b],*options),
                           "by_language": {lang: paired_counts(
                               [r for r in by_model[a] if r["language"] == lang],
                               [r for r in by_model[b] if r["language"] == lang], *options)
                               for lang in ("ar", "en")}}
    equal(report["tasks"]["paired"], pairs, "paired cluster stats")
    equal(report["summaries"], csv_rows, "flat report summary")
    with (artifacts / "ch34_summary.csv").open(newline="", encoding="utf-8") as f:
        actual = list(csv.DictReader(f))
    expected = [{k: "" if v is None else str(v) for k,v in row.items()} for row in csv_rows]
    equal(actual, expected, "independent CSV values")
    # Protocol flags ensure scores remain descriptive, not model selection.
    for r in (report["tasks"]["protocol"], report["language_model"]["protocol"]):
        equal(r["model_selection"], False, "no selection flag")
    equal(report["tasks"]["protocol"]["bootstrap_descriptive_only"], True, "bootstrap scope")
    equal(report["language_model"]["protocol"]["full_metrics_require_complete_coverage"], True,
          "LM denominator scope")
    return {"summary_rows": len(csv_rows), "paired_contrasts": len(pairs),
            "all_rows": csv_rows}


def check_budget(report, task_rows, text_rows):
    work = {k:sum(r[k] for r in task_rows if r[k] is not None) for k in TASK_COUNTERS[:-1]}
    work["peak_cache_bytes"] = max((r["peak_cache_bytes"] or 0 for r in task_rows),default=0)
    passage = {k:sum(r[k] for r in text_rows if r[k] is not None)
               for k in ("forward_calls","forward_token_positions")}
    failures = sum(r["status"] in ("failed", "timeout") for r in task_rows+text_rows)
    expected = {"task_runs": len(task_rows), "passage_runs": len(text_rows),
                "model_updates": 0, "historical_test_forwards": 0,
                "known_task_work": work, "known_passage_work": passage,
                "runtime_failed_or_timeout_runs": failures,
                "task_runs_without_work_counters": sum(r["forward_calls"] is None for r in task_rows),
                "passage_runs_without_work_counters": sum(r["forward_calls"] is None for r in text_rows)}
    equal(report["budget"], expected, "budget and counters")
    equal(report["status"], "PASS" if not failures else "FAIL", "engineering gate")
    equal(report["quality_gate"], "not_applied_no_model_selection", "no quality gate")
    for k in ("checkpoint_files_unchanged", "torch_rng_unchanged_during_evaluation",
              "python_rng_unchanged_during_evaluation"):
        equal(report[k], True, "recorded immutable state flag")
    return expected


def audit(artifacts=ROOT/"artifacts", root=ROOT):
    artifacts, root = Path(artifacts), Path(root)
    report = load(artifacts/"ch34_report.json")
    equal([report["chapter"], report["version"]], [34, 1], "report schema version")
    cfg, refs = check_config(root, report)
    checkpoints = check_model_lineage(cfg, refs, report)
    tasks, texts, manifest = read_data(root,refs,report)
    leakage = overlap_audit(root,tasks,texts,manifest,report["data"]["overlap_audit"])
    bpe = RawBPE(load(refs["tokenizer"]))
    prompts, plans = reencode_plans(bpe,tasks,texts,cfg,report)
    for name in ("ch34_task_runs.jsonl", "ch34_text_runs.jsonl", "ch34_summary.csv"):
        equal(meta(artifacts/name), report["artifacts"][name], "output artifact binding")
    task_rows = check_task_rows(jsonl(artifacts/"ch34_task_runs.jsonl"),tasks,prompts,cfg,bpe)
    text_rows = check_text_rows(jsonl(artifacts/"ch34_text_runs.jsonl"),texts,plans,cfg,bpe)
    summary = summaries_and_csv(artifacts,report,cfg,task_rows,text_rows,plans,texts)
    budget = check_budget(report,task_rows,text_rows)
    return {"status":"PASS", "chapter":34, "config_sha256":CONFIG_SHA,
            "data_manifest_sha256":digest(refs["dataset_manifest"]),
            "token_plan_sha256":cfg["token_plan_sha256"], "references_verified":len(refs),
            "manifest_files_verified":len(manifest["files"])+len(manifest["prior_sources"]),
            "checkpoints":checkpoints, "leakage":leakage, "budget":budget,
            "independent_task_rows":len(task_rows), "independent_passage_rows":len(text_rows),
            "independent_token_nll_entries":sum(len(r["token_nll"]) for r in text_rows
                                                if r["token_nll"] is not None),
            "unpacked_generated_token_ids":sum(len(r["output_ids"]) for r in task_rows
                                               if r["output_ids"] is not None),
            "task_score_mismatches":0, "summary_mismatches":0, **summary,
            "limitations":["No model execution: validates IDs/bytes/rewards/counts/reported token NLL sums.",
                           "Does not establish logits, greedy selection or runtime from records alone.",
                           "Weight SHA and recorded frozen flags checked; forward-only reference is separate.",
                           "Local lexical overlap guard, not semantic or external-corpus guarantee."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT/"artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.artifacts)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                      allow_nan=False)+"\n", encoding="utf-8")
    print(f"PASS {result['independent_task_rows']} task rows, {result['independent_passage_rows']} passages, "
          f"{result['independent_token_nll_entries']} per-target values; {digest(args.output)}")


if __name__ == "__main__":
    main()
