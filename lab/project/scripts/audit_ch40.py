"""CH40: independent stdlib release audit; no loading executable checkpoints.

Pinned parent hashes anchor the educational release. This verifies identities,
tensor bytes, reported denominators and release policy, not authorship, digital
signatures, a new model evaluation or a guarantee of runtime/platform safety.
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PARENT_ARCHIVE = "Arabic_LLM_S07_CH39_v0.3.0.zip"
PARENT_ARCHIVE_SHA = "ee95b6351509269b3414bd4a03328c50f36c50bc2f1fd116e84ca8cac84fc124"
PARENT_MANIFEST = "artifacts/ch40/parent_SHA256SUMS.txt"
PARENT_MANIFEST_SHA = "a383fe9aacdf6d41cabb37b5ea09693fad0ca91cf4c6d80172aa527d67c2e8cf"
RELEASE_MANIFEST = "artifacts/ch40/release_manifest.json"
PARENT_MUTABLE = ("CHANGELOG.md", "README.md")
MODEL_CONFIG = "artifacts/ch38/model_config.json"
MODEL_CONFIG_SHA = "70eb31554ef859f90671436335f4234e27a9742ff9c2d9a4959d9838a1783500"
TOKENIZER = "artifacts/ch38/tokenizer.json"
TOKENIZER_SHA = "fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c"
TRAINING_CONFIG = "configs/capstone/ch39_training.json"
TRAINING_CONFIG_SHA = "be2d36977d80921525af7f2b29cdd6f5494d858cb6a63803b54daa5c6c646138"
EVALUATION_CONFIG = "configs/capstone/ch39_evaluation.json"
EVALUATION_CONFIG_SHA = "de2256f96602f26a4aad288a52df4a89ec24f75b32f8c8e6d41bc405f5ad04de"
STAGES = {
    "base": {
        "checkpoint": "artifacts/ch38/terminal.ckpt",
        "checkpoint_sha256": "32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02",
        "model_sha256": "02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d",
        "evaluation": "artifacts/ch39/baseline_evaluation.json",
        "ledger_kind": "pretraining_checkpoint_with_optimizer_rng",
        "parent_stage": None,
    },
    "sft": {
        "checkpoint": "artifacts/ch39/sft.ckpt",
        "checkpoint_sha256": "bf39df5858eaae76ac1dc72b5823ad03772d988e58a070ac4f132080dca63a04",
        "model_sha256": "bc468a7200370c0cecd5fcae90da7f47543e76c5cd854967dacb843a7b702da8",
        "evaluation": "artifacts/ch39/sft_evaluation.json",
        "ledger_kind": "weights_only_not_training_resume",
        "parent_stage": "base",
    },
    "dpo": {
        "checkpoint": "artifacts/ch39/dpo.ckpt",
        "checkpoint_sha256": "776e9a9069ebe6a4c2025eed58be698a8460a995f12d31b989c1346523873061",
        "model_sha256": "663c9f10e6cb704f1eb92c758986a96b6b45c8291fd9eba2300edc55868b2bb7",
        "evaluation": "artifacts/ch39/dpo_evaluation.json",
        "ledger_kind": "weights_only_not_training_resume",
        "parent_stage": "sft",
    },
}
CHAPTERS = tuple(f"book/CH{i:02d}_AR.md" for i in range(1, 41))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=lambda s: require(False, "nonfinite JSON number"))


def read_json(path):
    return parse_json(path.read_bytes())


def safe_path(name):
    p = PurePosixPath(name)
    require(name == p.as_posix() and not p.is_absolute()
            and bool(p.parts) and all(part not in (".", "..", "") for part in p.parts)
            and "\\" not in name and ":" not in name
            and all(ord(c) >= 32 and ord(c) != 127 for c in name),
            f"unsafe/noncanonical path: {name!r}")
    return name


def parse_inventory(raw):
    out = {}
    for line in raw.decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match is not None, "invalid SHA256SUMS line")
        digest, path = match.groups()
        safe_path(path)
        require(path not in out and path != "SHA256SUMS.txt", "duplicate or self-listed entry")
        out[path] = digest
    require(bool(out), "empty inventory")
    return out


def check_inventory(root, inventory, mutable=()):
    # reject symbolic links anywhere in the path, then check every byte.
    checked = 0
    for rel, digest in inventory.items():
        path = root
        for part in PurePosixPath(rel).parts:
            path = path / part
            require(not path.is_symlink(), f"symbolic link in {rel}")
        require(path.is_file(), f"missing/nonregular file: {rel}")
        if rel not in mutable:
            require(file_sha(path) == digest, f"hash mismatch: {rel}")
            checked += 1
    return checked


def verify_parent(root, zip_path=None):
    copy = root / PARENT_MANIFEST
    require(not copy.is_symlink() and file_sha(copy) == PARENT_MANIFEST_SHA,
            "parent manifest is not original")
    raw = copy.read_bytes()
    inventory = parse_inventory(raw)
    require(len(inventory) == 1022 and set(PARENT_MUTABLE) <= set(inventory),
            "parent inventory coverage")
    require(set(CHAPTERS[:-1]) <= set(inventory), "prior chapter coverage")
    immutable = check_inventory(root, inventory, PARENT_MUTABLE)
    if zip_path is not None:
        require(file_sha(zip_path) == PARENT_ARCHIVE_SHA, "parent ZIP hash")
        with ZipFile(zip_path) as z:
            names = z.namelist()
            expected = {"Arabic_LLM/" + p for p in inventory}
            expected.add("Arabic_LLM/SHA256SUMS.txt")
            require(len(names) == len(set(names)) and set(names) == expected,
                    "parent ZIP membership")
            require(z.read("Arabic_LLM/SHA256SUMS.txt") == raw,
                    "parent ZIP manifest identity")
            for rel, digest in inventory.items():
                payload = z.read("Arabic_LLM/" + rel)
                require(hashlib.sha256(payload).hexdigest() == digest, f"parent ZIP entry: {rel}")
    return {"parent_inventory_files": len(inventory),
            "immutable_verified_files": immutable,
            "mutable_documentation_paths": list(PARENT_MUTABLE)}


def expected_shapes(c):
    d, kv, ff = c["d_model"], c["n_kv_heads"] * c["head_dim"], c["ffn_hidden_dim"]
    shapes = {"final_norm.weight": [d], "token_embedding.weight": [c["vocab_size"], d]}
    layer = {"attention.out_weight": [d, d], "attention.qkv.q_weight": [d, d],
             "attention.qkv.k_weight": [kv, d], "attention.qkv.v_weight": [kv, d],
             "ffn.down_weight": [d, ff], "ffn.gate_weight": [ff, d], "ffn.up_weight": [ff, d],
             "norm1.weight": [d], "norm2.weight": [d]}
    for i in range(c["n_layers"]):
        shapes.update({f"blocks.{i}.{name}": shape for name, shape in layer.items()})
    return shapes


def inspect_checkpoint(root, stage, config):
    spec = STAGES[stage]
    path = root / spec["checkpoint"]
    require(file_sha(path) == spec["checkpoint_sha256"], f"{stage} pinned checkpoint")
    expected = expected_shapes(config)
    values = {}
    count = 0
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate checkpoint members")
        manifest = parse_json(z.read("manifest.json"))
        require(manifest["format"] == "arabic_llm.training_checkpoint"
                and manifest["byte_order"] == "little", "raw checkpoint format")
        meta_raw = z.read("metadata.json")
        require(len(meta_raw) == manifest["metadata"]["nbytes"] and
                hashlib.sha256(meta_raw).hexdigest() == manifest["metadata"]["sha256"],
                "checkpoint metadata hash")
        meta = parse_json(meta_raw)
        used = {"metadata.json", "manifest.json"}
        for entry in manifest["tensors"]:
            member = safe_path(entry["member"])
            require(re.fullmatch(r"tensor-[0-9]{6}\.bin", member) is not None
                    and member not in used, "unexpected/repeated tensor member")
            used.add(member)
            raw = z.read(member)
            digest = hashlib.sha256(raw).hexdigest()
            require(len(raw) == entry["nbytes"] and digest == entry["sha256"],
                    "tensor size/hash")
            name = entry["name"]
            if not name.startswith("model/"):
                require(stage == "base" and name.startswith(("moment1/", "moment2/", "rng/")),
                        "unexpected non-model checkpoint tensor")
                continue
            name = name.removeprefix("model/")
            shape = expected.get(name)
            require(shape is not None and name not in values and shape == entry["shape"]
                    and entry["dtype"] == "float32", "tensor geometry")
            n = math.prod(shape)
            numbers = array("f")
            numbers.frombytes(raw)
            if sys.byteorder != "little":
                numbers.byteswap()
            require(numbers.itemsize == 4 and len(raw) == n * 4 and len(numbers) == n
                    and all(math.isfinite(x) for x in numbers), "invalid model values")
            values[name] = {"shape": shape, "dtype": "torch.float32", "sha256": digest}
            count += n
        require(used == set(names) and set(values) == set(expected), "checkpoint coverage")
    digest = hashlib.sha256(canonical(values)).hexdigest()
    require(count == 918656 and len(values) == 38 and digest == spec["model_sha256"],
            "recomputed model identity")
    if stage == "base":
        require(meta["format"] == "arabic_llm.training_checkpoint.ch21.v1"
                and meta["binding"]["config"] == config, "pretraining metadata")
    else:
        b = meta["binding"]
        parent = STAGES[spec["parent_stage"]]
        parent_key = "base_checkpoint_sha256" if stage == "sft" else "sft_checkpoint_sha256"
        require(meta["kind"] == "weights_only" and meta["resumable"] is False
                and meta["format"] == f"arabic_llm.{stage}_weights"
                and meta["model_sha256"] == digest
                and b["model_config"] == config and b["tokenizer_sha256"] == TOKENIZER_SHA
                and b[parent_key] == parent["checkpoint_sha256"]
                and b[f"{stage}_config_sha256"] == TRAINING_CONFIG_SHA, "alignment binding")
        if stage == "dpo":
            require(b["reference_model_sha256"] == parent["model_sha256"], "DPO reference")
    return {"parameters": count, "model_tensor_count": len(values),
            "checkpoint_bytes": path.stat().st_size, **spec}


def verify_evaluations(root, stages):
    comparison_path = root / "artifacts/ch39/comparison.json"
    comparison = read_json(comparison_path)
    require(comparison["status"] == "PASS" and comparison["same_tasks_and_targets"] is True
            and comparison["fixed_terminal_selection"] is True
            and comparison["stages"] == list(STAGES)
            and comparison["evaluation_plan_sha256"] == EVALUATION_CONFIG_SHA
            and comparison["training_config_sha256"] == TRAINING_CONFIG_SHA
            and comparison["tokenizer_sha256"] == TOKENIZER_SHA, "comparison binding")
    metrics = {}
    task_ids = None
    for stage, spec in stages.items():
        report = read_json(root / spec["evaluation"])
        row = comparison["by_stage"][stage]
        require(report["stage"] == stage and report["status"] == "PASS"
                and report["checkpoint_sha256"] == row["checkpoint_sha256"] == spec["checkpoint_sha256"]
                and report["model_sha256"] == row["model_sha256"] == spec["model_sha256"]
                and report["tokenizer_sha256"] == TOKENIZER_SHA
                and report["evaluation_plan_sha256"] == EVALUATION_CONFIG_SHA
                and report["training_config_sha256"] == TRAINING_CONFIG_SHA
                and report["parameter_count"] == spec["parameters"], "evaluation binding")
        ev = report["evaluation"]
        s = ev["summary"]
        reserved = report["ch38_reserved"]["summary"]
        require(s == row["tasks"] and reserved == row["ch38_reserved"]
                and len(ev["records"]) == s["attempts"] == 24
                and s["successes"] == 0 and s["valid_tool_schema_count"] == 0
                and s["tool_denominator"] == 6 and s["teacher_forced_target_count"] == 348
                and len(report["ch38_reserved"]["records"]) == reserved["document_count"] == 14
                and reserved["target_count"] == 2160 and ev["weights_mutated"] is False,
                "evaluation denominator/quality facts")
        ids = [r["id"] for r in ev["records"]]
        require(len(set(ids)) == 24 and (task_ids is None or task_ids == ids),
                "evaluation tasks differ")
        task_ids = ids
        tool_records = [r for r in ev["records"] if r["kind"] == "tool"]
        require(sum(r["score"]["success"] for r in ev["records"]) == s["successes"]
                and len(tool_records) == s["tool_denominator"]
                and sum(r["score"]["schema_valid"] is True for r in tool_records) == s["valid_tool_schema_count"]
                and sum(r["teacher_forced"]["target_count"] for r in ev["records"]) == s["teacher_forced_target_count"]
                and sum(r["target_count"] for r in report["ch38_reserved"]["records"]) == reserved["target_count"],
                "record-level denominator mismatch")
        require(sum(r["attempts"] for r in ev["by_kind"].values()) == 24
                and len(ev["by_kind"]) == 4 and all(r["attempts"] == 6 for r in ev["by_kind"].values())
                and sorted(r["attempts"] for r in ev["by_language"].values()) == [12, 12],
                "group denominator")
        metrics[stage] = {
            "exact_correct": s["successes"], "exact_attempts": s["attempts"],
            "valid_tool_schema": s["valid_tool_schema_count"], "tool_attempts": s["tool_denominator"],
            "teacher_forced_nll": s["teacher_forced_mean_nll"],
            "teacher_forced_targets": s["teacher_forced_target_count"],
            "reserved_plain_nll": reserved["mean_nll"],
            "reserved_plain_targets": reserved["target_count"],
            "evaluation_sha256": file_sha(root / spec["evaluation"]),
        }
    return {"source": "artifacts/ch39/comparison.json", "source_sha256": file_sha(comparison_path),
            "by_stage": metrics, "new_quality_evaluation": False,
            "quality_gate": "not_demonstrated", "promoted_stage": None,
            "visible_authored_grouped_tasks_not_blind": True,
            "note": "0/24 exact in every stage; teacher-forced NLL is not answer accuracy."}


def build_manifest(root, parent_zip=None):
    parent = verify_parent(root, parent_zip)
    for path in CHAPTERS:
        p = root / path
        require(p.is_file() and not p.is_symlink() and p.stat().st_size > 100,
                f"missing/empty chapter: {path}")
    for rel, sha in ((MODEL_CONFIG, MODEL_CONFIG_SHA), (TOKENIZER, TOKENIZER_SHA),
                     (TRAINING_CONFIG, TRAINING_CONFIG_SHA), (EVALUATION_CONFIG, EVALUATION_CONFIG_SHA)):
        require(file_sha(root / rel) == sha, f"pinned identity: {rel}")
    c = read_json(root / MODEL_CONFIG)
    stages = {s: inspect_checkpoint(root, s, c) for s in STAGES}
    quality = verify_evaluations(root, stages)
    return {
        "schema": "arabic_llm.ch40_release_manifest.v1",
        "chapter": 40,
        "release_scope": "educational_reference_not_production",
        "parent": {"archive": PARENT_ARCHIVE, "archive_sha256": PARENT_ARCHIVE_SHA,
                   "inventory": PARENT_MANIFEST, "inventory_sha256": PARENT_MANIFEST_SHA, **parent},
        "chapter_count": len(CHAPTERS),
        "chapters": [{"path": p, "sha256": file_sha(root / p)} for p in CHAPTERS],
        "model_config": {"path": MODEL_CONFIG, "sha256": MODEL_CONFIG_SHA, "geometry": c},
        "tokenizer": {"path": TOKENIZER, "sha256": TOKENIZER_SHA},
        "training_config": {"path": TRAINING_CONFIG, "sha256": TRAINING_CONFIG_SHA},
        "evaluation_config": {"path": EVALUATION_CONFIG, "sha256": EVALUATION_CONFIG_SHA},
        "stages": stages,
        "quality": quality,
        "policy": {"explicit_stage_selection": True, "default_stage": None,
                   "model_output_tool_execution": False, "new_training_in_release": False,
                   "pickle_loading": False, "checkpoint_scope": "bundled pinned artifacts only",
                   "digest_scope": "identity/integrity, not cryptographic publisher signature",
                   "weights_frozen": True, "production_ready": False},
    }


def verify_final_inventory(root):
    inventory = parse_inventory((root / "SHA256SUMS.txt").read_bytes())
    checked = check_inventory(root, inventory)
    actual = set()
    for p in root.rglob("*"):
        require(not p.is_symlink(), f"symlink in final tree: {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if rel != "SHA256SUMS.txt":
                actual.add(rel)
    require(actual == set(inventory), "final inventory does not cover the exact file set")
    require(RELEASE_MANIFEST in inventory and PARENT_MANIFEST in inventory,
            "final manifest coverage")
    return checked


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--parent-zip", type=Path)
    p.add_argument("--write-manifest", action="store_true",
                   help="create release_manifest.json exactly once")
    p.add_argument("--verify-final-manifest", action="store_true",
                   help="verify exact sealed SHA256SUMS.txt file set; use after packaging")
    p.add_argument("--output", type=Path, help="new audit result JSON (keep outside sealed tree)")
    a = p.parse_args(argv)
    root = a.root.resolve()
    if a.write_manifest and a.verify_final_manifest:
        p.error("seal release manifest before final inventory verification")
    if a.verify_final_manifest and a.output is not None and a.output.resolve().is_relative_to(root):
        p.error("audit output must be outside sealed tree")
    actual = build_manifest(root, a.parent_zip)
    manifest_path = root / RELEASE_MANIFEST
    if a.write_manifest:
        with manifest_path.open("x", encoding="utf-8") as f:
            json.dump(actual, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(read_json(manifest_path) == actual, "release manifest mismatch")
    count = verify_final_inventory(root) if a.verify_final_manifest else None
    result = {"status": "PASS_ENGINEERING", "chapter_count": actual["chapter_count"],
              "parent_inventory_files": actual["parent"]["parent_inventory_files"],
              "parent_immutable_verified_files": actual["parent"]["immutable_verified_files"],
              "parent_archive_verified": a.parent_zip is not None,
              "model_tensors_rehashed": sum(s["model_tensor_count"] for s in actual["stages"].values()),
              "model_values_per_stage": 918656, "quality_gate": actual["quality"]["quality_gate"],
              "promoted_stage": actual["quality"]["promoted_stage"],
              "release_manifest_sha256": file_sha(manifest_path),
              "sealed_files_verified": count,
              "scope": "stdlib identity/structure and reported metrics, not numerical forward/retraining"}
    if a.output is not None:
        with a.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, sort_keys=True, indent=2)
            f.write("\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
