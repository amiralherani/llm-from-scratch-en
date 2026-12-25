"""Rebuild CH38 in a new directory, then compare deterministic outputs byte for byte."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FILES = ("tokenizer.json", "model_config.json", "data_manifest.json",
         "terminal.ckpt", "training_report.json")
# Pilot measurements are frozen inputs of this run, not deterministic outputs.
ORACLES = {"ch38_audit.json": "audit_ch38.py",
           "ch38_full_prefix_oracle.json": "verify_ch38_inference.py"}

def reproduce(root: Path) -> dict:
    root = root.resolve()
    env = os.environ.copy()
    env.update(PYTHONPATH=str(root/"src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               ATEN_CPU_CAPABILITY="avx2", PYTHONDONTWRITEBYTECODE="1")
    reference = root/"artifacts/ch38"
    hashes = {}
    with TemporaryDirectory(prefix="ch38-replay-") as work:
        out = Path(work)/"bundle"
        subprocess.run([sys.executable, str(root/"scripts/train_ch38.py"),
                        "--root", str(root), "--output-dir", str(out)],
                       env=env, cwd=root, check=True)
        for name in FILES:
            original, candidate = reference/name, out/name
            if original.read_bytes() != candidate.read_bytes():
                raise ValueError("Replay differs: "+name)
            hashes[name] = sha256(candidate.read_bytes()).hexdigest()
        for target, script in ORACLES.items():
            candidate = Path(work)/target
            subprocess.run([sys.executable,str(root/"scripts"/script),
                            "--bundle",str(out),"--output",str(candidate)],
                           env=env,cwd=root,check=True)
            original = root/"artifacts"/target
            if original.read_bytes()!=candidate.read_bytes():
                raise ValueError("Replay oracle differs: "+target)
            hashes[target] = sha256(candidate.read_bytes()).hexdigest()
        candidate = Path(work)/"budget.json"
        subprocess.run([sys.executable,str(root/"scripts/ch38_budget.py"),
                        "--model-config",str(out/"model_config.json"),"--output",str(candidate)],
                       env=env,cwd=root,check=True)
        if candidate.read_bytes()!=(reference/"budget.json").read_bytes():
            raise ValueError("Replay budget differs")
        hashes["budget.json"] = sha256(candidate.read_bytes()).hexdigest()
    return {"chapter":38, "status":"PASS", "byte_identical_files":len(hashes),
            "sha256":hashes, "scope":"CPU FP32 same locked runtime; full retraining from random init",
            "excluded":"pilot and training timing; measured process RSS varies"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=reproduce(a.root)
    raw=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            f.write(raw)
    print(raw,end="")
