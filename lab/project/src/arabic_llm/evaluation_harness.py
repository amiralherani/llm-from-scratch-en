"""CH34: deterministic evaluation accounting, independent of the engine and of PyTorch.

Every expected cell enters the denominator even on failure or when the row is missing.
The full NLL/PPL is published only with coverage of all the targets declared in advance.
No execution of the generated text, and no reliance on a result that the generation row claims.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import math
import random
import unicodedata


LANGUAGES = ("ar", "en")
CATEGORIES = ("math", "reading", "boundary")
INPUT_STATUSES = ("completed", "incomplete", "failed", "timeout", "invalid")
OUTCOMES = ("correct", "incorrect", "invalid", "incomplete", "failed", "timeout", "missing")
BUDGET_STOPS = ("max_new_tokens", "context_limit")
DIGIT_ALPHABETS = ("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9")
ASCII_TRIM = " \t\n\r"
MAX_ANSWER_BYTES = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _record(obj):
    """We accept the trusted data record or its JSON representation."""
    if isinstance(obj, Mapping):
        return dict(obj)
    converter = getattr(obj, "to_dict", None)
    _require(callable(converter), "record must be mapping or expose to_dict")
    result = converter()
    _require(isinstance(result, Mapping), "to_dict must return mapping")
    return dict(result)


def _nonempty(value):
    return type(value) is str and bool(value) and bool(value.strip())


def normalize_short_answer(text, answer_kind):
    """Narrow normalization: one choice word A/B, or an integer with an optional '-' sign.

    An outer ASCII trim only; we do not remove punctuation/vowel marks or inner spaces.
    We make all the digits of only one of three uniform sets ASCII.
    We do not accept +7, 07, -0 or 7.0, and do not extract a number from an explanation or JSON.
    """
    _require(answer_kind in ("integer", "choice"), "unknown answer_kind")
    if type(text) is not str:
        return None
    try:
        size = len(text.encode("utf-8", errors="strict"))
    except UnicodeEncodeError:
        return None
    if not 1 <= size <= MAX_ANSWER_BYTES:
        return None
    core = unicodedata.normalize("NFC", text.strip(ASCII_TRIM))
    if answer_kind == "choice":
        if core in ("A", "a"):
            return "A"
        if core in ("B", "b"):
            return "B"
        return None
    negative = core.startswith("-")
    digits = core[1:] if negative else core
    if not digits:
        return None
    for alphabet in DIGIT_ALPHABETS:
        if all(c in alphabet for c in digits):
            if digits[0] == alphabet[0] and (len(digits) > 1 or negative):
                return None
            normalized = "".join(str(alphabet.index(c)) for c in digits)
            return ("-" if negative else "") + normalized
    return None


def _trusted_task(prompt):
    p = _record(prompt)
    for field in ("id", "group_id"):
        _require(_nonempty(p.get(field)), f"invalid prompt {field}")
    _require(p.get("language") in LANGUAGES, "invalid prompt language")
    _require(p.get("category") in CATEGORIES, "invalid prompt category")
    kind = p.get("answer_kind")
    _require(kind in ("integer", "choice"), "invalid answer_kind")
    _require((p["category"] == "math") == (kind == "integer"),
             "task category and answer kind mismatch")
    expected = p.get("expected")
    _require(type(expected) is str and normalize_short_answer(expected, kind) == expected,
             "expected answer must already be canonical")
    return p


def score_task(prompt, row):
    """We derive the score from the trusted contract and the engine's state, not from a text claiming correctness."""
    p = _trusted_task(prompt)
    r = _record(row)
    # an evaluation row has no right to swap the answer or the task type.
    for f in ("id", "group_id", "category", "language", "answer_kind", "expected"):
        if f in r:
            _require(r[f] == p[f], f"prompt metadata mismatch: {f}")
    status = r.get("status")
    stop = r.get("stop_reason")
    _require(status in INPUT_STATUSES, "unknown task status")
    if status == "completed":
        _require(stop == "eos", "completed requires EOS")
    elif status == "incomplete":
        _require(stop in BUDGET_STOPS, "incomplete requires budget stop")
    elif status in ("failed", "timeout"):
        _require(stop is None, "failed/timeout cannot claim a generation stop")
    else:
        _require(stop in (None, "eos", *BUDGET_STOPS), "invalid stop reason")
    normalized = None
    if status == "completed":
        normalized = normalize_short_answer(r.get("output_text"), p["answer_kind"])
        outcome = ("invalid" if normalized is None else
                   "correct" if normalized == p["expected"] else "incorrect")
    else:
        outcome = status
    return {"outcome": outcome, "score": int(outcome == "correct"),
            "normalized_output": normalized}


def _method_names(methods):
    _require(not isinstance(methods, (str, bytes)), "methods must be a sequence")
    names = tuple(methods)
    _require(bool(names) and all(_nonempty(n) and "->" not in n for n in names),
             "invalid method name")
    _require(len(set(names)) == len(names), "duplicate method name")
    return names


def _task_table(prompts):
    table = {}
    grouped = defaultdict(list)
    for prompt in prompts:
        p = _trusted_task(prompt)
        _require(p["id"] not in table, "duplicate task id")
        table[p["id"]] = p
        grouped[p["group_id"]].append(p)
    _require(bool(table), "empty expected task table")
    for group, members in grouped.items():
        _require(sorted(p["language"] for p in members) == ["ar", "en"],
                 f"group must have exactly one AR and one EN task: {group}")
        _require(len({p["category"] for p in members}) == 1 and
                 len({p["answer_kind"] for p in members}) == 1 and
                 len({p["expected"] for p in members}) == 1,
                 f"category/answer mismatch within group: {group}")
    return table


def _task_bucket(rows):
    expected = len(rows)
    _require(expected > 0, "empty task denominator")
    counts = Counter(r["outcome"] for r in rows)
    observed = expected - counts["missing"]
    valid = counts["correct"] + counts["incorrect"]
    engine_completed = sum(r["status"] == "completed" for r in rows)
    stop_counts = Counter(r["stop_reason"] for r in rows if r["stop_reason"] is not None)
    # None is separate from EOS or budget-end reasons.
    return {
        "expected": expected,
        "observed": observed,
        "coverage": observed / expected,
        "completed_valid": valid,
        "valid_coverage": valid / expected,
        "engine_completed": engine_completed,
        "accuracy": counts["correct"] / expected,
        **{name: counts[name] for name in OUTCOMES},
        "stop_reasons": dict(sorted(stop_counts.items())),
        "no_stop_reason": expected - sum(stop_counts.values()),
    }


def _buckets(rows, field, fn):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {str(key): fn(group) for key, group in sorted(groups.items())}


def _paired_task_stats(before, after, *, replicates, seed):
    """A descriptive bootstrap by the bilingual group unit; we do not assume the two languages are independent."""
    b = {(r["id"], r["sample_index"]): r for r in before}
    a = {(r["id"], r["sample_index"]): r for r in after}
    _require(b.keys() == a.keys(), "paired slot mismatch")
    counts = Counter()
    clusters = defaultdict(list)
    for key in sorted(b):
        left, right = b[key], a[key]
        v, w = left["score"], right["score"]
        pair = (v, w)
        counts[{(0, 0): "both_wrong", (0, 1): "improved",
                (1, 0): "regressed", (1, 1): "both_correct"}[pair]] += 1
        clusters[left["group_id"]].append(w - v)
    keys = sorted(clusters)
    totals = [(sum(clusters[key]), len(clusters[key])) for key in keys]
    rng = random.Random(seed)
    deltas = []
    for _ in range(replicates):
        chosen = rng.choices(totals, k=len(totals))
        deltas.append(sum(x[0] for x in chosen) / sum(x[1] for x in chosen))
    deltas.sort()
    lo = math.floor(0.025 * (replicates - 1))
    hi = math.ceil(0.975 * (replicates - 1))
    n = len(b)
    return {
        "expected": n,
        **{name: counts[name] for name in ("both_wrong", "improved", "regressed", "both_correct")},
        "delta_accuracy": (counts["improved"] - counts["regressed"]) / n,
        "bootstrap": {"unit": "bilingual_group", "groups": len(keys),
                      "replicates": replicates, "seed": seed, "lower": deltas[lo],
                      "upper": deltas[hi], "descriptive_only": True,
                      "percentiles": [0.025, 0.975]},
    }


def summarize_task_runs(prompts, runs, *, methods, samples_per_prompt=1,
                        contrasts=(), bootstrap_replicates=2000, bootstrap_seed=202634):
    """We build the Cartesian product before reviewing any result; a missing one is not excluded.

    sample_index starts from zero. A matching seed is a condition for the paired comparison,
    not a guarantee that different generators' samples are equal. No choosing of the best model here.
    """
    names = _method_names(methods)
    _require(type(samples_per_prompt) is int and 1 <= samples_per_prompt <= 1000,
             "invalid samples_per_prompt")
    _require(type(bootstrap_replicates) is int and 1 <= bootstrap_replicates <= 100_000,
             "invalid bootstrap_replicates")
    _require(type(bootstrap_seed) is int and 0 <= bootstrap_seed < 2**63,
             "invalid bootstrap seed")
    table = _task_table(prompts)
    pairs = []
    for pair in contrasts:
        _require(type(pair) in (tuple, list) and len(pair) == 2, "invalid contrast")
        a, b = pair
        _require(a in names and b in names and a != b and (a, b) not in pairs,
                 "unknown, repeated or self contrast")
        pairs.append((a, b))
    found, seeds = {}, {}
    for run in runs:
        r = _record(run)
        model, pid, i = r.get("model_name"), r.get("id"), r.get("sample_index")
        _require(type(model) is str and model in names, "unknown model")
        _require(type(pid) is str and pid in table, "unknown task id")
        _require(type(i) is int and 0 <= i < samples_per_prompt, "invalid sample_index")
        key = (model, pid, i)
        _require(key not in found, "duplicate task slot")
        seed = r.get("seed")
        _require(type(seed) is int and 0 <= seed < 2**63, "invalid seed")
        _require(seeds.setdefault((pid, i), seed) == seed, "paired seed mismatch")
        scored = score_task(table[pid], r)
        # if the script wrote the score earlier, we check it instead of trusting it.
        for f, expected in scored.items():
            if f in r:
                _require(type(r[f]) is type(expected) and r[f] == expected,
                         f"claimed {f} mismatch")
        found[key] = scored | {"status": r["status"], "stop_reason": r.get("stop_reason"),
                               "seed": seed}
    rows_by_model = {}
    for model in names:
        rows = []
        for pid in sorted(table):
            p = table[pid]
            for i in range(samples_per_prompt):
                result = found.get((model, pid, i))
                if result is None:
                    result = {"outcome": "missing", "score": 0, "normalized_output": None,
                              "status": "missing", "stop_reason": None, "seed": None}
                rows.append({"model_name": model, "id": pid, "group_id": p["group_id"],
                             "language": p["language"], "category": p["category"],
                             "sample_index": i, **result})
        rows_by_model[model] = rows
    summaries = {}
    for name, rows in rows_by_model.items():
        groups = _buckets(rows, "group_id", _task_bucket)
        summaries[name] = {
            "overall": _task_bucket(rows),
            "by_language": _buckets(rows, "language", _task_bucket),
            "by_category": _buckets(rows, "category", _task_bucket),
            "by_group": groups,
            "by_sample_index": _buckets(rows, "sample_index", _task_bucket),
            "groups_all_slots_correct": sum(group["accuracy"] == 1 for group in groups.values()),
            "expected_groups": len(groups),
        }
    paired = {}
    for a, b in pairs:
        left, right = rows_by_model[a], rows_by_model[b]
        paired[f"{a}->{b}"] = {
            **_paired_task_stats(left, right, replicates=bootstrap_replicates, seed=bootstrap_seed),
            "by_language": {
                lang: _paired_task_stats([r for r in left if r["language"] == lang],
                                         [r for r in right if r["language"] == lang],
                                         replicates=bootstrap_replicates, seed=bootstrap_seed)
                for lang in LANGUAGES
            },
        }
    return {
        "methods": summaries,
        "paired": paired,
        "slot_outcomes": [r for name in names for r in rows_by_model[name]],
        "protocol": {"schema_version": 1, "expected_prompts": len(table),
                     "samples_per_prompt": samples_per_prompt,
                     "accuracy_denominator": "all_expected_slots_missing_and_failures_score_zero",
                     "normalization": "ascii_outer_trim_nfc_single_A_B_or_homogeneous_integer",
                     "bootstrap_unit": "bilingual_group", "bootstrap_descriptive_only": True,
                     "paired_seed_check": True, "model_selection": False},
    }


def _text_table(texts):
    table = {}
    grouped = defaultdict(list)
    for text in texts:
        t = _record(text)
        for f in ("id", "group_id", "text"):
            _require(_nonempty(t.get(f)), f"invalid text {f}")
        _require(t.get("language") in LANGUAGES, "invalid text language")
        _require(t["id"] not in table, "duplicate text id")
        try:
            t["utf8_bytes"] = len(t["text"].encode("utf-8", errors="strict"))
        except UnicodeEncodeError as exc:
            raise ValueError("invalid trusted text UTF-8") from exc
        table[t["id"]] = t
        grouped[t["group_id"]].append(t["language"])
    _require(bool(table), "empty expected texts")
    for group, langs in grouped.items():
        _require(sorted(langs) == ["ar", "en"],
                 f"text group must have exactly one AR and one EN passage: {group}")
    return table


def _nonnegative_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def _nll_aggregate(rows):
    # sum_nll includes one EOS in each text, and content_sum_nll leaves it out.
    n = sum(r["target_count"] for r in rows)
    content_n = sum(r["content_target_count"] for r in rows)
    bytes_n = sum(r["utf8_bytes"] for r in rows)
    loss = math.fsum(r["sum_nll"] for r in rows)
    content_loss = math.fsum(r["content_sum_nll"] for r in rows)
    mean = loss / n
    try:
        ppl = math.exp(mean)
    except OverflowError:
        ppl = None
    bpb = content_loss / bytes_n / math.log(2)
    if not math.isfinite(bpb):
        bpb = None
    # we do not write Infinity in JSON; NLL stays valid even on an overflow in exp.
    return {"target_count": n, "sum_nll": loss, "mean_nll": mean,
            "perplexity": ppl, "perplexity_overflow": ppl is None,
            "content_target_count": content_n, "content_sum_nll": content_loss,
            "utf8_bytes": bytes_n, "bits_per_byte": bpb,
            "bits_per_byte_overflow": bpb is None}


_NLL_FIELDS = ("target_count", "sum_nll", "mean_nll", "perplexity", "perplexity_overflow",
               "content_target_count", "content_sum_nll", "utf8_bytes", "bits_per_byte",
               "bits_per_byte_overflow")


def _text_bucket(rows):
    expected = len(rows)
    _require(expected > 0, "empty text denominator")
    counts = Counter(r["status"] for r in rows)
    observed = expected - counts["missing"]
    valid = [r for r in rows if r["status"] == "completed"]
    counts_known = all(r["expected_target_count"] is not None for r in rows)
    expected_targets = (sum(r["expected_target_count"] for r in rows) if counts_known else None)
    aggregate = _nll_aggregate(valid) if valid else None
    complete = len(valid) == expected and counts_known
    return {
        "expected": expected, "observed": observed, "coverage": observed / expected,
        "completed_valid": len(valid), "valid_coverage": len(valid) / expected,
        **{s: counts[s] for s in ("missing", "failed", "timeout", "invalid", "incomplete")},
        "expected_target_count": expected_targets,
        "observed_target_count": sum(r["target_count"] for r in valid),
        "expected_utf8_bytes": sum(r["expected_utf8_bytes"] for r in rows),
        "complete_denominator": complete,
        **(aggregate if complete else dict.fromkeys(_NLL_FIELDS)),
        "observed_subset": aggregate,
    }


def summarize_language_model(texts, rows, *, methods, expected_target_counts=None):
    """PPL = exp(sum NLL / sum target_count), not the mean of the documents' PPL.

    We link the number of targets to the frozen tokenizer contract (content + EOS) outside the rows.
    If the count in advance is missing or a document fails, we publish only a description of the observed part;
    we do not claim that this is an evaluation of the whole set of texts.
    """
    names = _method_names(methods)
    table = _text_table(texts)
    if expected_target_counts is None:
        declared = dict.fromkeys(table)
    else:
        _require(isinstance(expected_target_counts, Mapping)
                 and set(expected_target_counts) == set(table), "expected target ids mismatch")
        declared = dict(expected_target_counts)
        for pid, count in declared.items():
            _require(type(count) is int and 2 <= count <= table[pid]["utf8_bytes"] + 1,
                     "expected content+EOS count invalid")
    found = {}
    shared_counts = {}
    for row in rows:
        r = _record(row)
        model, pid, status = r.get("model_name"), r.get("id"), r.get("status")
        _require(type(model) is str and model in names, "unknown text model")
        _require(type(pid) is str and pid in table, "unknown text id")
        _require(status in INPUT_STATUSES, "unknown text status")
        key = (model, pid)
        _require(key not in found, "duplicate text row")
        t = table[pid]
        for f in ("group_id", "language"):
            if f in r:
                _require(r[f] == t[f], f"text metadata mismatch: {f}")
        rowdata = {"status": status}
        if status == "completed":
            n, content_n, byte_n = (r.get(f) for f in
                                     ("target_count", "content_target_count", "utf8_bytes"))
            loss, content_loss = (r.get(f) for f in ("sum_nll", "content_sum_nll"))
            _require(type(n) is int and type(content_n) is int and
                     content_n >= 1 and n == content_n + 1, "text needs content + one EOS")
            _require(type(byte_n) is int and byte_n == t["utf8_bytes"],
                     "UTF-8 byte count mismatch")
            _require(content_n <= byte_n, "content target count exceeds bytes")
            if declared[pid] is not None:
                _require(n == declared[pid], "target count does not match frozen tokenizer")
            _require(shared_counts.setdefault(pid, n) == n, "method target count mismatch")
            _require(_nonnegative_number(loss) and _nonnegative_number(content_loss) and
                     content_loss <= loss, "invalid or inconsistent NLL")
            rowdata.update(target_count=n, content_target_count=content_n,
                           utf8_bytes=byte_n, sum_nll=float(loss),
                           content_sum_nll=float(content_loss))
        else:
            # a failure has no right to pass a partial loss as complete.
            _require(all(r.get(f) is None for f in
                         ("target_count", "content_target_count", "sum_nll", "content_sum_nll")),
                     "failed/incomplete text row cannot supply score")
        found[key] = rowdata
    summaries = {}
    for name in names:
        model_rows = [
            {"id": pid, "language": t["language"], "group_id": t["group_id"],
             "expected_target_count": declared[pid], "expected_utf8_bytes": t["utf8_bytes"],
             **found.get((name, pid), {"status": "missing"})}
            for pid, t in sorted(table.items())
        ]
        summaries[name] = {
            "overall": _text_bucket(model_rows),
            "by_language": _buckets(model_rows, "language", _text_bucket),
            "by_group": _buckets(model_rows, "group_id", _text_bucket),
        }
    return {
        "methods": summaries,
        "protocol": {"schema_version": 1, "expected_passages": len(table),
                     "expected_target_counts_bound": expected_target_counts is not None,
                     "nll_unit": "nats", "ppl_denominator": "all_content_targets_plus_one_EOS_per_passage",
                     "bits_per_byte_denominator": "raw_UTF8_content_bytes_excludes_EOS_NLL",
                     "full_metrics_require_complete_coverage": True,
                     "partial_metrics": "observed_subset_only_not_comparable_full_scores",
                     "model_selection": False},
    }
