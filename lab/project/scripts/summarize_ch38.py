"""Summarize actual CH38 observations without selecting a checkpoint."""
from pathlib import Path
import json
import csv
import argparse

ROOT=Path(__file__).resolve().parents[1]

def summarize(out: Path, root: Path = ROOT):
    a=root/"artifacts/ch38"
    r=json.loads((a/"training_report.json").read_bytes())
    d=json.loads((a/"data_manifest.json").read_bytes())
    audit=json.loads((root/"artifacts/ch38_audit.json").read_bytes())
    oracle=json.loads((root/"artifacts/ch38_full_prefix_oracle.json").read_bytes())
    if r["status"]!=audit["status"] or r["status"]!=oracle["status"] or r["status"]!="PASS":
        raise ValueError("expected PASS records")
    if not r["checkpoint_sha256"]==audit["checkpoint_sha256"]==oracle["checkpoint_sha256"]:
        raise ValueError("mismatched checkpoint")
    obs=r["observations"]
    first,last=obs[0],obs[-1]
    best=min(obs, key=lambda x:x["val"]["mean_nll"])
    report={
        "chapter":38, "engineering_status":"PASS", "quality_status":"insufficient text; overfit signal",
        "model":r["model"], "parameters":r["parameters"],
        "documents":audit["documents"],"groups":audit["groups"],"split_documents":audit["split_documents"],
        "bpe_merges":audit["train_only_bpe_merges_verified"],
        "train_targets_per_epoch":r["train_targets_per_epoch"],"val_targets_per_pass":r["val_targets_per_pass"],
        "epochs":len(r["epoch_stats"]),"trained_targets":r["trained_targets"],
        "successful_updates":r["successful_updates"],"skipped_windows":r["skipped_windows"],
        "train_nll_initial":first["train"]["mean_nll"],"train_nll_terminal":last["train"]["mean_nll"],
        "val_nll_initial":first["val"]["mean_nll"],"val_nll_terminal":last["val"]["mean_nll"],
        "val_ppl_initial":first["val"]["perplexity"],"val_ppl_terminal":last["val"]["perplexity"],
        "val_content_bpb_initial":first["val"]["content_bpb"],"val_content_bpb_terminal":last["val"]["content_bpb"],
        "best_descriptive_val_epoch":best["epoch"],"best_descriptive_val_nll":best["val"]["mean_nll"],
        "selection":"fixed terminal, not validation selection",
        "overfit_signal":last["val"]["mean_nll"]>best["val"]["mean_nll"],
        "checkpoint_bytes":r["checkpoint_bytes"],"checkpoint_sha256":r["checkpoint_sha256"],
        "model_sha256":r["final_model_sha256"],"resume_verification":r["resume_verification"],
        "independent_audit_tensors":audit["tensor_members_verified"],
        "greedy_match_decisions":oracle["greedy_decisions"],"valid_utf8_cases":oracle["valid_utf8_cases"],
        "max_stored_kv_bytes":oracle["max_stored_kv_bytes"],
        "full_prefix_positions":oracle["full_prefix_positions"],"cached_positions":oracle["cached_positions"],
        "test_tokens_encoded":r["test_tokens_encoded"],"test_model_forwards":r["test_model_forwards"],
        "historical_weights_loaded":r["historical_weights_loaded"],
        "limits":["CPU FP32 only; no CUDA/Windows validation",
                  "Artificial original bilingual educational paragraphs; thematic overlap possible",
                  "reference 15.7M profile synthetic pilot only, no reference weights",
                  "no blind benchmark, SFT, assistant quality, production service or network testing"],
    }
    out.mkdir(parents=True,exist_ok=True)
    with (out/"report.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False); f.write("\n")
    with (out/"learning_curves.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["epoch","train_nll","val_nll","train_ppl","val_ppl","train_content_bpb","val_content_bpb"])
        for x in obs: writer.writerow([x["epoch"],x["train"]["mean_nll"],x["val"]["mean_nll"],
                                      x["train"]["perplexity"],x["val"]["perplexity"],
                                      x["train"]["content_bpb"],x["val"]["content_bpb"]])
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts/ch38")
    a=p.parse_args(); print(json.dumps(summarize(a.output_dir),ensure_ascii=False,sort_keys=True))
