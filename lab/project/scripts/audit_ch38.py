"""CH38: independent stdlib audit of split, BPE, checkpoint bytes and metrics.

No project tokenizer, torch, training code, or inference is imported. Reading
raw heldout metadata for split/dedup is permitted; never tokenize heldout text.
A digest checks identity, not authorship or cryptographic authenticity.
"""
from array import array
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import unicodedata
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def file_sha(path):
    return digest(path.read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf8")


def load(path):
    return json.loads(path.read_bytes())


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def ranked_split(groups, seed, ratios):
    """Reproduce stratified hash-rank for a single bilingual stratum."""
    ranked = sorted(groups, key=lambda g: (digest(canonical([seed, g])), g))
    products = [len(ranked) * p for p in ratios]
    require(sum(ratios) == 100, "invalid ratios")
    quotas = [n // 100 for n in products]
    order = sorted(range(3), key=lambda i: (-(products[i] % 100), i))
    for i in order[:len(ranked) - sum(quotas)]:
        quotas[i] += 1
    a, b, _ = quotas
    return {"train": set(ranked[:a]), "val": set(ranked[a:a+b]),
            "test": set(ranked[a+b:])}


def merge_once(ids, pair, new):
    """Merge non-overlapping adjacent pairs from left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def independent_bpe(texts, target, threshold):
    """Byte-level BPE oracle, with document boundaries and deterministic ties."""
    data = [list(t.encode("utf8")) for t in texts]
    rules = []
    for new in range(259, target):
        counts = Counter(p for ids in data for p in zip(ids, ids[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < threshold:
            break
        rules.append(list(pair))
        data = [merge_once(ids, pair, new) for ids in data]
    return rules, data


def encode_known(text, rules):
    ids = list(text.encode("utf8"))
    for new, pair in enumerate(rules, 259):
        ids = merge_once(ids, tuple(pair), new)
    return ids


def count_expected_parameters(c):
    """Independent formula, no model implementation."""
    v, d, layers = c["vocab_size"], c["d_model"], c["n_layers"]
    hkv, hd, f = c["n_kv_heads"], c["head_dim"], c["ffn_hidden_dim"]
    require(c["tie_embeddings"] and not c["linear_bias"], "architecture")
    return v*d + layers*(2*d*d + 2*d*hkv*hd + 3*d*f + 2*d) + d


def expected_shapes(c):
    v, d, layers = c["vocab_size"], c["d_model"], c["n_layers"]
    kv, f = c["n_kv_heads"]*c["head_dim"], c["ffn_hidden_dim"]
    shapes = {"token_embedding.weight": [v, d], "final_norm.weight": [d]}
    for i in range(layers):
        for suffix, shape in {
            "attention.out_weight": [d, d], "attention.qkv.q_weight": [d, d],
            "attention.qkv.k_weight": [kv, d], "attention.qkv.v_weight": [kv, d],
            "ffn.down_weight": [d, f], "ffn.gate_weight": [f, d], "ffn.up_weight": [f, d],
            "norm1.weight": [d], "norm2.weight": [d],
        }.items():
            shapes[f"blocks.{i}.{suffix}"] = shape
    return shapes


def check_checkpoint(path, report, model_config, data_manifest_sha):
    """Read raw archive and check numerical finiteness, named moments and RNG."""
    require(file_sha(path) == report["checkpoint_sha256"], "checkpoint SHA")
    require(path.stat().st_size == report["checkpoint_bytes"], "checkpoint size")
    weights, roles = {}, defaultdict(dict)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(set(names)) == len(names) and z.testzip() is None, "checkpoint ZIP")
        manifest = json.loads(z.read("manifest.json"))
        require(manifest["byte_order"] == "little", "checkpoint byte order")
        raw = z.read("metadata.json")
        meta = json.loads(raw)
        require(len(raw) == manifest["metadata"]["nbytes"] and
                digest(raw) == manifest["metadata"]["sha256"], "metadata bytes")
        require(meta["binding"] == report["binding"] and
                meta["binding"]["data_sha256"] == data_manifest_sha and
                meta["binding"]["config"] == model_config and
                meta["binding"]["run_sha256"] == digest(canonical(report["run_contract"])),
                "checkpoint binding")
        total = report["successful_updates"]
        require(total > 0 and meta["engine"]["completed_updates"] ==
                meta["engine"]["attempted_windows"] == total and
                report["attempted_windows"] == total, "updates")
        require(meta["cursor"] == report["cursor"] and
                meta["cursor"] == {"epoch": len(meta["binding"]["windows_per_epoch"]),
                                   "next_window": 0}, "terminal cursor")
        require(meta["engine"]["precision"] == "fp32" and
                meta["engine"]["scaler"] is None, "optimizer precision")
        require(meta["engine"]["schedule"]["total_steps"] == total,
                "schedule total")
        require(all(v is False for v in meta["model"]["modes"].values()), "eval flags")
        require(all(v is True for v in meta["model"]["trainable"].values()), "trainable flags")
        members = {"manifest.json", "metadata.json"}
        for entry in manifest["tensors"]:
            name = entry["name"]
            role, param = name.split("/", 1)
            raw = z.read(entry["member"])
            n = math.prod(entry["shape"])
            require(name and entry["member"] not in members and
                    param not in roles[role], "duplicate tensor name/member")
            members.add(entry["member"])
            dtype = entry["dtype"]
            require(dtype in ("float32", "uint8") and
                    digest(raw) == entry["sha256"] and
                    len(raw) == entry["nbytes"] == n * {"float32": 4, "uint8": 1}[dtype],
                    "tensor bytes")
            roles[role][param] = entry["shape"]
            if role == "rng":
                require(dtype == "uint8" and param == "torch_cpu", "RNG tensor")
                continue
            require(role in ("model", "moment1", "moment2") and dtype == "float32",
                    "tensor role/dtype")
            a = array("f")
            a.frombytes(raw)
            if sys.byteorder != "little":
                a.byteswap()
            require(all(math.isfinite(v) for v in a), "nonfinite tensor")
            if role == "moment2":
                require(all(v >= 0 for v in a), "negative AdamW second moment")
            if role == "model":
                weights[param] = {"shape": entry["shape"], "dtype": "torch.float32",
                                  "sha256": entry["sha256"]}
        require(set(names) == members, "unmanifested ZIP members")
        require(set(roles) == {"model", "moment1", "moment2", "rng"} and
                roles["model"] == roles["moment1"] == roles["moment2"] == expected_shapes(model_config),
                "exact architecture/moment shape map")
        params = sum(math.prod(shape) for shape in roles["model"].values())
        require(params == report["parameters"] == count_expected_parameters(model_config),
                "parameter count")
        weight_sha = digest(canonical(weights))
        require(weight_sha == report["final_model_sha256"] != report["initial_model_sha256"],
                "weight digest or unchanged random init")
        optimizer_names = [p for g in meta["optimizer"]["groups"] for p in g["params"]]
        require(len(optimizer_names) == len(set(optimizer_names)) and
                set(optimizer_names) == set(weights) == set(meta["optimizer"]["steps"]) ==
                set(meta["model"]["trainable"]), "optimizer parameter names")
        require(all(s == total for s in meta["optimizer"]["steps"].values()), "optimizer steps")
    return {"tensor_members_verified": len(manifest["tensors"]),
            "model_parameter_tensors": len(weights), "parameters": params,
            "model_parameter_bytes": 4*params, "optimizer_moment_elements_each": params,
            "model_sha256": weight_sha, "checkpoint_sha256": report["checkpoint_sha256"],
            "all_model_and_moment_floats_finite": True, "all_second_moments_nonnegative": True}


def check_ledger(report, counts, split_language_counts, content_bytes):
    observations = report["observations"]
    epochs = len(report["windows_per_epoch"])
    expected = report["successful_updates"]
    require(len(observations) == epochs+1 and
            sum(report["windows_per_epoch"]) == expected, "observation/update totals")
    for epoch, row in enumerate(observations):
        require(row["epoch"] == epoch, "epoch index")
        for split, n in counts.items():
            m = row[split]
            require(m["target_count"] == n and math.isfinite(m["mean_nll"]) and
                    {k:x["target_count"] for k,x in m["by_language"].items()} == split_language_counts[split] and
                    math.isclose(m["mean_nll"], m["sum_nll"]/n, abs_tol=1e-12) and
                    math.isclose(m["perplexity"], math.exp(m["mean_nll"]), abs_tol=1e-9) and
                    math.isclose(sum(x["sum_nll"] for x in m["by_language"].values()),
                                 m["sum_nll"], abs_tol=1e-7) and
                    sum(x["target_count"] for x in m["by_language"].values()) == n,
                    "NLL/PPL language ledger")
            bp = m["content_bpb"]
            require(bp["utf8_bytes"] == content_bytes[split] and
                    math.isclose(bp["bits_per_byte"], bp["sum_nll"]/math.log(2)/bp["utf8_bytes"],
                                 abs_tol=1e-12), "content BPB")
    entries = report["windows"]
    settings = report["run_contract"]["config"]["training"]
    warmup, peak, floor = settings["warmup_steps"], settings["peak_lr"], settings["min_lr"]
    start = max(1, warmup)
    def lr_for(i):
        if warmup and i < warmup:
            return peak*i/warmup
        if i == start:
            return peak
        if i == expected:
            return floor
        return floor+(peak-floor)*(1+math.cos(math.pi*(i-start)/(expected-start)))/2
    require(len(entries) == expected, "window count")
    for i, row in enumerate(entries, 1):
        require(row["attempt"] == row["update"] == i and not row["skipped"] and
                row["skip_reason"] is None and row["target_count"] > 0 and
                row["micro_batches"] == row["processed_micro_batches"] and
                row["clipped_grad_norm"] <= settings["max_grad_norm"]*(1+1e-6) and
                math.isclose(row["lr"], lr_for(i), abs_tol=1e-14) and
                all(math.isfinite(row[k]) and row[k] >= 0 for k in
                    ("grad_norm", "clipped_grad_norm", "sum_nll", "mean_nll", "lr")) and
                math.isclose(row["mean_nll"], row["sum_nll"]/row["target_count"],
                             rel_tol=1e-12), "invalid successful window")
        if i > 1:
            require(row["cursor_before"] == entries[i-2]["cursor_after"], "cursor gap")
    require(entries[0]["cursor_before"] == {"epoch": 0, "next_window": 0} and
            entries[-1]["cursor_after"] == report["cursor"], "cursor endpoints")
    targets = Counter()
    for row in entries:
        targets[row["epoch"]] += row["target_count"]
    require(targets == {i: counts["train"] for i in range(1, epochs+1)} and
            sum(targets.values()) == report["trained_targets"], "target coverage")
    require(not report["test_tokens_encoded"] and not report["test_model_forwards"] and
            not report["historical_weights_loaded"], "reported holdout/history")
    resume = report["resume_verification"]
    require(resume["status"] == "PASS" and resume["exact_metrics"] and
            resume["exact_model_and_optimizer"] and resume["continued_from_restored_engine"] and
            resume["update"] == sum(report["windows_per_epoch"][:settings["resume_after_epoch"]])+1,
            "resume verification ledger")
    require(resume["model_sha_before"] == observations[settings["resume_after_epoch"]]["model_sha256"],
            "resume before weight digest")
    return {"updates": expected, "trained_targets": sum(targets.values()), "epochs": epochs,
            "window_ledger_consistent": True}


def audit(bundle, output, *, root=ROOT):
    config_path = root/"configs/capstone/ch38_data.json"
    require(file_sha(config_path) == "0af16b2a3fada1d4d91a346076731cd2169815e9ab5679e7caff6c0bbd10b1e3",
            "frozen data config")
    cfg = load(config_path)
    data = cfg["data"]
    manifest_path = bundle/"data_manifest.json"
    dm = load(manifest_path)
    report = load(bundle/"training_report.json")
    train_cfg_path = root/"configs/capstone/ch38_training.json"
    require(report["run_contract"]["config_sha256"] == file_sha(train_cfg_path) and
            report["run_contract"]["config"] == load(train_cfg_path), "training config identity")
    model_cfg = load(bundle/"model_config.json")
    for name, sha in dm["hashes"].items():
        p = root/name if "/" in name else bundle/name
        require(file_sha(p) == sha, f"manifest SHA {name}")
    corpus = [json.loads(x) for x in (root/data["path"]).read_text("utf8").splitlines()]
    docs = {d["id"]: d for d in corpus}
    require(len(docs) == len(corpus) == 100, "corpus size/unique IDs")
    groups = defaultdict(list)
    for row in corpus:
        groups[row["group_id"]].append(row["language"])
    require(len(groups) == 50 and all(sorted(l) == ["ar", "en"] for l in groups.values()),
            "bilingual stratum")
    require(len({normalize(d["text"]) for d in corpus}) == len(corpus) and
            dm["normalized_duplicate_count"] == 0, "normalized duplicates")
    expected_groups = ranked_split(groups, data["split_seed"], data["ratios"])
    for s, gs in expected_groups.items():
        ids = {d["id"] for d in corpus if d["group_id"] in gs}
        require(set(dm["split_group_ids"][s]) == gs and
                set(dm["split_document_ids"][s]) == ids and
                len(dm["split_document_ids"][s]) == len(ids), "split membership")
    train_ids = dm["split_document_ids"]["train"]
    require(dm["tokenizer"]["fit_document_ids"] == train_ids and
            dm["tokenizer"]["fit_split"] == "train" and
            dm["reserved_test"]["encoded_documents"] == 0 and
            dm["reserved_test"]["encoded_tokens"] == 0 and not dm["reserved_test"]["scored"],
            "train-only ledger")
    # The next two code paths see train or validation texts only, never test.
    merges, train_lists = independent_bpe([docs[i]["text"] for i in train_ids],
                                          data["vocab_target"], data["min_frequency"])
    tokenizer = load(bundle/"tokenizer.json")
    require(tokenizer["merges"] == merges and tokenizer["vocab_size"] == len(merges)+259
            == model_cfg["vocab_size"], "independent BPE mismatch")
    require(model_cfg["tokenizer_sha256"] == file_sha(bundle/"tokenizer.json"), "tokenizer binding")
    counts = {}
    split_language_counts, content_bytes = {}, {}
    for s in ("train", "val"):
        ids = dm["split_document_ids"][s]
        seq = train_lists if s == "train" else [encode_known(docs[i]["text"], merges) for i in ids]
        c = dict(zip(ids, map(len, seq), strict=True))
        observed = dm["encoding_stats"][s]
        require(sum(c.values()) == observed["content_tokens"] and
                sum(c.values()) + len(c) == observed["target_tokens"] and
                c == {x["id"]: x["content_tokens"] for x in observed["per_document"]},
                "independent encoding counts")
        counts[s] = observed["target_tokens"]
        by_language = Counter()
        for i in ids:
            by_language[docs[i]["language"]] += c[i]+1
        split_language_counts[s] = dict(by_language)
        content_bytes[s] = sum(len(docs[i]["text"].encode("utf8")) for i in ids)
    require(report["train_targets_per_epoch"] == counts["train"] and
            report["val_targets_per_pass"] == counts["val"], "report target totals")
    checkpoint = check_checkpoint(bundle/"terminal.ckpt", report, model_cfg,
                                  file_sha(manifest_path))
    ledger = check_ledger(report, counts, split_language_counts, content_bytes)
    result = {"chapter": 38, "status": "PASS", "documents": len(corpus), "groups": len(groups),
              "split_documents": {s: len(dm["split_document_ids"][s]) for s in expected_groups},
              "train_only_bpe_merges_verified": len(merges), "train_targets": counts["train"],
              "validation_targets": counts["val"], "split_targets_by_language": split_language_counts,
              "content_utf8_bytes_by_split": content_bytes, "reserved_test_encoded_by_audit": 0,
              **checkpoint, **ledger,
              "limitations": "Independent stdlib split/BPE/checkpoint/ledger audit; raw holdout visible for grouping and dedup only. No model forward or optimizer replay; self-consistent hashes are not authenticity proof."}
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print("CH38 independent BPE, checkpoint and window ledger audit PASS")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"artifacts/ch38")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.bundle, a.output)
