"""Replay CH39 data verification, fresh baseline, SFT, DPO and evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import argparse
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=("baseline_evaluation.json","sft.ckpt","dpo.ckpt","training_report.json",
       "sft_evaluation.json","dpo_evaluation.json","comparison.json","comparison.csv")

def reproduce(root):
    root=root.resolve()
    env=dict(os.environ,PYTHONPATH=str(root/"src"),OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",ATEN_CPU_CAPABILITY="avx2",PYTHONDONTWRITEBYTECODE="1")
    def run(script,*args):
        subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,args)],
                       env=env,cwd=root,check=True)
    hashes={}
    def compare(a,b,key):
        raw=a.read_bytes()
        if raw!=b.read_bytes():
            raise ValueError("Replay differs: "+key)
        hashes[key]=sha256(raw).hexdigest()
    with TemporaryDirectory(prefix="ch39-replay-") as tmp:
        temp=Path(tmp); out=temp/"bundle"; out.mkdir()
        run("build_ch39_data.py")
        run("prepare_ch39_data.py","--output",temp/"data_audit.json")
        compare(temp/"data_audit.json",root/"artifacts/ch39_data_audit.json","ch39_data_audit.json")
        run("evaluate_ch39.py","--stage","base","--artifact-dir",out,"--output-dir",out)
        ref=root/"artifacts/ch39"
        compare(out/"baseline_evaluation.json",ref/"baseline_evaluation.json","baseline_evaluation.json")
        run("train_ch39.py","--output-dir",out,"--baseline",out/"baseline_evaluation.json")
        run("evaluate_ch39.py","--stage","aligned","--artifact-dir",out,"--output-dir",out)
        for name in FILES:
            compare(out/name,ref/name,name)
        run("audit_ch39.py","--bundle",out,"--output",temp/"audit.json")
        compare(temp/"audit.json",root/"artifacts/ch39_audit.json","ch39_audit.json")
    return {"chapter":39,"status":"PASS","byte_identical_files":len(hashes),"sha256":hashes,
            "scope":"fresh baseline; full SFT and DPO retraining from frozen CH38; CPU FP32 same runtime",
            "excluded":"timings/RSS and prior independent evaluator replay; no cross-platform guarantee"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    r=reproduce(a.root)
    raw=json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if a.output:
        with a.output.open("x",encoding="utf-8") as f: f.write(raw)
    print(raw,end="")
