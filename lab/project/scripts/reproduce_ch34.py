"""Recompute in a temporary folder and check that the deterministic outputs match exactly."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch34_report.json","ch34_task_runs.jsonl","ch34_text_runs.jsonl","ch34_summary.csv")

def reproduce():
    with tempfile.TemporaryDirectory(prefix="ch34-replay-") as tmp:
        out=Path(tmp)
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch34.py"),"--output-dir",str(out)],
                       cwd=ROOT,check=True)
        for name in FILES:
            expected=(ROOT/"artifacts"/name).read_bytes()
            actual=(out/name).read_bytes()
            if actual!=expected: raise ValueError(f"replay mismatch: {name}")
            print("PASS",name,sha256(actual).hexdigest())
    print("PASS 4/4 deterministic artifacts byte-identical. Timing excluded.")

if __name__=="__main__":
    reproduce()
