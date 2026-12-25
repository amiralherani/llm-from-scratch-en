"""CH39 read-only evaluation of fixed baseline and aligned checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from arabic_llm.capstone_inference import configure_cpu_runtime
from arabic_llm.ch39_eval import (
    ROOT, PLAN_SHA256, STAGES, compare_reports, evaluate_ch38_reserved, evaluate_tasks,
    file_sha, load_plan, require,
)
from arabic_llm.sft_checkpoint import model_digest

STAGE_FILES = {"base": "baseline_evaluation.json", "sft": "sft_evaluation.json",
               "dpo": "dpo_evaluation.json"}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def run_stage(stage: str, *, root: Path, artifact_dir: Path, output_dir: Path) -> dict:
    from arabic_llm.ch39_data import load_ch39_data
    from arabic_llm.ch39_train import load_ch39_base

    require(stage in STAGES, "unknown stage")
    configure_cpu_runtime()
    plan = load_plan(root)
    data = load_ch39_data(root)
    training_path = root/"configs/capstone/ch39_training.json"
    training_sha = file_sha(training_path)
    train_plan = json.loads(training_path.read_bytes())
    require(train_plan["evaluation_protocol_sha256"] == PLAN_SHA256, "train/eval plan mismatch")
    require(train_plan["data"]["manifest_sha256"] == data.manifest_sha256, "train/eval dataset mismatch")
    tok_path = root/"artifacts/ch38/tokenizer.json"
    if stage == "base":
        ckpt = root/"artifacts/ch38/terminal.ckpt"
        model,tok,meta = load_ch39_base(root=root)
    else:
        from arabic_llm.ch39_train import load_ch39_aligned
        ckpt = artifact_dir/f"{stage}.ckpt"
        model,tok,meta = load_ch39_aligned(stage, root=root, artifact_dir=artifact_dir)
    checkpoint_sha = file_sha(ckpt)
    digest = model_digest(model)
    if isinstance(meta, dict):
        if "checkpoint_sha256" in meta:
            require(meta["checkpoint_sha256"] == checkpoint_sha, "loader checkpoint SHA mismatch")
        if "model_sha256" in meta:
            require(meta["model_sha256"] == digest, "loader model SHA mismatch")
    if stage == "base":
        require(digest == "02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d",
                "CH38 base weights do not match archived lineage")
    model.eval()
    tasks = evaluate_tasks(model, tok, data.evaluation, tokenizer_path=tok_path)
    plain = evaluate_ch38_reserved(model, tok, root)
    require(model_digest(model) == digest and file_sha(ckpt) == checkpoint_sha,
            "evaluation mutated model or file")
    report = {"chapter": 39, "status": "PASS", "stage": stage,
              "training_config_sha256": training_sha,
              "data_manifest_sha256": file_sha(root/"data/ch39/manifest.json"),
              "evaluation_plan_sha256": PLAN_SHA256, "eval_data_sha256": file_sha(root/"data/ch39/eval.jsonl"),
              "tokenizer_sha256": file_sha(tok_path), "model_sha256": digest,
              "checkpoint_sha256": checkpoint_sha, "parameter_count": sum(p.numel() for p in model.parameters()),
              "generation_budget": plan["task_budget"], "evaluation": tasks,
              "ch38_reserved": plain, "notes": plan["limits"],
              "comparison_policy": "Fixed baseline and terminal stages; no test-based selection; no tool execution"}
    output = output_dir / STAGE_FILES[stage]
    write_json(output, report)
    score = tasks["summary"]
    print(f"CH39 {stage} evaluation PASS: {score['successes']}/{score['attempts']} greedy, "
          f"assistant NLL {score['teacher_forced_mean_nll']:.6f}, "
          f"plain LM NLL {plain['summary']['mean_nll']:.6f}", flush=True)
    return report


def compare(output_dir: Path) -> dict:
    reports = [json.loads((output_dir / STAGE_FILES[s]).read_bytes()) for s in STAGES]
    result = compare_reports(reports)
    write_json(output_dir/"comparison.json", result)
    cols = ("stage", "attempts", "successes", "accuracy", "eos_count", "valid_utf8_count",
            "tool_denominator", "valid_tool_schema_count", "teacher_forced_target_count",
            "teacher_forced_mean_nll", "teacher_forced_perplexity", "ch38_test_target_count",
            "ch38_test_mean_nll", "ch38_test_perplexity", "ch38_test_content_bits_per_byte")
    with (output_dir/"comparison.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, cols, lineterminator="\n")
        writer.writeheader()
        for stage in STAGES:
            s = result["by_stage"][stage]
            row = {c:s["tasks"][c] for c in cols if c in s["tasks"]}
            row.update(stage=stage, **{"ch38_test_"+key:s["ch38_reserved"][key]
                       for key in ("target_count","mean_nll","perplexity","content_bits_per_byte")})
            writer.writerow(row)
    print("CH39 fixed paired comparison PASS", flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=(*STAGES,"compare","aligned"), required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--artifact-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    a = p.parse_args()
    art = a.artifact_dir or a.root/"artifacts/ch39"
    output = a.output_dir or art
    if a.stage == "compare":
        compare(output)
    elif a.stage == "aligned":
        for stage in STAGES[1:]:
            run_stage(stage, root=a.root, artifact_dir=art, output_dir=output)
        compare(output)
    else:
        run_stage(a.stage, root=a.root, artifact_dir=art, output_dir=output)
