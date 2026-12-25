"""CH29: an independent rerun, chosen in advance, of twenty test transcripts after the evaluation gate.
We do not use generate_chat, the evaluator or the reward module to recompute the generation.
We restore the same weights with the runner's contract, and use the independent BPE/template/softmax from CH27.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from run_ch29 import load_config, prepare_models
from arabic_llm.sft_checkpoint import model_digest
from verify_ch27_generation import (
    independent_bpe, independent_prompt, independent_seed, direct_rollout, require, sha,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/evaluation/ch29.json"
CONFIG_SHA256 = "e19ea6a554467a14ab769427bf9cc7781ec2de6e9caad8a00277b065782cc171"


def select_first_group(rows):
    """A selection rule set before the results; both languages for the same key."""
    require(len(rows) == 8 and len({r["id"] for r in rows}) == 8, "test coverage")
    group_id = min(r["group_id"] for r in rows)
    group = sorted((r for r in rows if r["group_id"] == group_id), key=lambda r: r["id"])
    require(len(group) == 2 and {r["language"] for r in group} == {"ar", "en"},
            "first group must have both languages")
    return group


def build_oracle(artifacts):
    require(sha(CONFIG) == CONFIG_SHA256, "predeclared configuration changed")
    cfg = load_config()
    oracle = cfg["oracle_subset"]
    require(oracle == {
        "models": ["base", "sft", "dpo", "bootstrap", "grpo"],
        "sample_indices": [0, 1], "selection": "first lexicographically sorted group_id, both language records",
        "split": "test", "transcripts": 20}, "predeclared direct oracle changed")
    # we open the test only after the initial report and the fingerprints of its assets exist.
    report_path = artifacts / "ch29_report.json"
    report = json.loads(report_path.read_bytes())
    require(report["chapter"] == 29 and report["status"] == "PASS"
            and report["config_sha256"] == CONFIG_SHA256, "primary report not validated")
    raw = artifacts / "ch29_rollouts.jsonl"
    require(sha(raw) == report["artifacts"][raw.name]["sha256"], "primary rollout hash drift")
    rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines()]
    key = lambda r: (r["model"], r["split"], r["id"], r["sample_index"])
    index = {key(r):r for r in rows}
    require(len(rows)==len(index)==1000 and sum(r["split"]=="test" for r in rows)==200,
            "primary rollout size/coverage")

    models, metadata, _ = prepare_models(cfg)
    require(set(models) == set(oracle["models"]), "model set")
    require(torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == 1,
            "CPU deterministic contract")
    tokenizer_path = ROOT / cfg["references"]["tokenizer"]["path"]
    manifest_path = ROOT / cfg["references"]["dataset_manifest"]["path"]
    manifest = json.loads(manifest_path.read_bytes())
    test_path = manifest_path.parent / "test.jsonl"
    require(sha(test_path) == manifest["files"]["test"]["sha256"], "test data hash")
    subset = select_first_group([json.loads(x) for x in test_path.read_text(encoding="utf-8").splitlines()])
    ranks, token_bytes = independent_bpe(tokenizer_path)
    transcripts = []
    model_checks = {}
    for name in oracle["models"]:
        model = models[name]
        require(not any(m.training for m in model.modules()) and
                all(not p.requires_grad and p.grad is None and
                    p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
                "frozen eval model")
        before = model_digest(model)
        require(before == metadata[name]["model_sha256_before"] ==
                report["models"][name]["model_sha256_before"] ==
                report["models"][name]["model_sha256_after"], "primary model lineage")
        ckpt = ROOT / cfg["references"][name + "_checkpoint"]["path"]
        file_before = sha(ckpt)
        rng = torch.get_rng_state().clone()
        py_rng = random.getstate()
        for record in subset:
            prompt = independent_prompt(record["messages"], ranks)
            for i in oracle["sample_indices"]:
                seed = independent_seed(cfg, record["id"], i)
                temperature = 0.0 if i == 0 else 1.0
                trial = direct_rollout(model, prompt, cfg, temperature, seed, token_bytes)
                row = {"model":name, "split":"test", "id":record["id"],
                       "group_id":record["group_id"], "language":record["language"],
                       "sample_index":i, "seed":seed, "temperature":temperature,
                       "method":"greedy" if i==0 else "sample", **trial}
                expected = index[key(row)]
                for field in ("group_id","language","seed","temperature","method",
                              "prompt_ids","generated_ids","stop_reason","text","utf8_valid"):
                    require(row[field] == expected[field], f"direct transcript mismatch {key(row)} {field}")
                require(expected["top_k"] is None, "action support changed")
                transcripts.append({**row, "matches_ch29_rollout":True})
        require(model_digest(model)==before and sha(ckpt)==file_before and
                torch.equal(rng,torch.get_rng_state()) and py_rng==random.getstate()
                and all(not p.requires_grad and p.grad is None for p in model.parameters()),
                "model, checkpoint or RNG changed")
        model_checks[name]={"model_sha256_before":before,"model_sha256_after":model_digest(model),
                            "checkpoint_sha256":file_before,"unchanged":True}
    require(len(transcripts)==20, "direct transcript count")
    steps=[s for r in transcripts for s in r["steps"]]
    return {
        "chapter":29,"status":"PASS","config_sha256":CONFIG_SHA256,
        "primary_report_sha256":sha(report_path),"primary_rollouts_sha256":sha(raw),
        "subset":oracle,"selected_record_ids":[r["id"] for r in subset],
        "totals":{"transcripts":len(transcripts),"matched_transcripts":len(transcripts),
                  "direct_model_forwards":len(steps),"updates":0},
        "precision":{"model_logits":"float32","probabilities":"float64",
                     "max_total_mass_error":max(abs(s["total_probability"]-1) for s in steps),
                     "max_pad_probability":max(s["pad_probability"] for s in steps),
                     "max_bos_probability":max(s["bos_probability"] for s in steps)},
        "model_checks":model_checks,"transcripts":transcripts,
        "scope":"Post-evaluation independent replay of predeclared subset; no training, tuning or new model selection; not all 1000 forwards.",
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    output=args.output or args.artifacts/"ch29_generation_oracle.json"
    result=build_oracle(args.artifacts)
    output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    t=result["totals"]
    print(f"PASS CH29 direct generation oracle: {t['matched_transcripts']}/{t['transcripts']} transcripts, {t['direct_model_forwards']} direct forwards; BOS/PAD exactly zero.")
    print("SHA-256",sha(output))


if __name__=="__main__":
    main()
