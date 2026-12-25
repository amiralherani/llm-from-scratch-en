"""CH38 training, producing evidence that can be rerun; it does not overwrite the weights."""
from __future__ import annotations
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import platform
import resource
from time import perf_counter
import torch
from arabic_llm.capstone_inference import configure_cpu_runtime
from arabic_llm.ch38_data import prepare_ch38_data
from arabic_llm.ch38_train import ROOT, build_plan, train_model, restore_model
from arabic_llm.sft_checkpoint import model_digest

def write_json(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write("\n")
def progress(row):
    print(json.dumps({"epoch":row["epoch"],"train_nll":row["train"]["mean_nll"],
                      "val_nll":row["val"]["mean_nll"],"val_ppl":row["val"]["perplexity"]}),
          flush=True)

def run(out:Path, root:Path=ROOT):
    out=Path(out); root=Path(root)
    out.mkdir(parents=True,exist_ok=True)
    for name in ("terminal.ckpt","training_report.json","training_timing.json"):
        if (out/name).exists():
            raise FileExistsError(str(out/name))
    configure_cpu_runtime()
    start=perf_counter()
    # always rebuild the data in a separate space; we do not trust an old copy on disk.
    with TemporaryDirectory(prefix="ch38_data_rebuild_") as tmp:
        prepared=prepare_ch38_data(Path(tmp),root=root)
        for name in ("tokenizer.json","model_config.json","data_manifest.json"):
            raw=(Path(tmp)/name).read_bytes()
            dst=out/name
            if dst.exists():
                if dst.read_bytes()!=raw:
                    raise ValueError("Existing artifact differs from rebuilt data: "+name)
            else:
                with dst.open("xb") as f:
                    f.write(raw)
        plan=build_plan(prepared,root=root)
        prep_seconds=perf_counter()-start
        result=train_model(plan,out/"terminal.ckpt",progress=progress)
        # reopening the final container after checking its fingerprint.
        start=perf_counter()
        restored=restore_model(plan,out/"terminal.ckpt",
                               expected_sha256=result.report["checkpoint_sha256"])
        same=model_digest(restored.engine.model)==result.report["final_model_sha256"]
        if not same:
            raise ValueError("terminal reload digest differs")
        report=dict(result.report,terminal_reload_model_digest_exact=True)
        write_json(out/"training_report.json",report)
        timing={**result.timing,"preparation_seconds":prep_seconds,
                "restore_seconds":perf_counter()-start,
                "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "torch":torch.__version__,"python":platform.python_version(),
                "platform":platform.platform(),"threads":torch.get_num_threads(),
                "cpu_capability":torch.backends.cpu.get_cpu_capability(),
                "scope":"process peak RSS; times not deterministic or production benchmarks"}
        write_json(out/"training_timing.json",timing)
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts/ch38")
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    result=run(a.output_dir,a.root)
    print(json.dumps({k:result[k] for k in ("status","parameters","successful_updates",
             "trained_targets","checkpoint_sha256","final_model_sha256")}),flush=True)
