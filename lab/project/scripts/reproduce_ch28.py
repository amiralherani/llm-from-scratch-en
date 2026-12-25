"""Rerun CH28 in full in a separate process; match all the pieces byte for byte."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch28_report.json","ch28_bootstrap.ckpt","ch28_grpo.ckpt",
       "ch28_bootstrap_history.jsonl","ch28_control_history.jsonl","ch28_train_rollouts.jsonl",
       "ch28_grpo_history.jsonl","ch28_eval_rollouts.jsonl")

def main():
    # the historical CH23 weight needs the real AVX2 signature. We do not change the checkpoint check.
    env=dict(os.environ)
    env["ATEN_CPU_CAPABILITY"]="avx2"
    env["PYTHONPATH"]=str(ROOT/"src")
    with TemporaryDirectory(prefix="ch28-replay-") as temp:
        replay=Path(temp)
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch28.py"),"--output-dir",str(replay)],
                       cwd=ROOT,env=env,check=True)
        for file in FILES:
            first=(ROOT/"artifacts"/file).read_bytes()
            second=(replay/file).read_bytes()
            if first!=second:
                raise RuntimeError(f"CH28 replay mismatch: {file}")
            print(f"PASS byte-identical {file}: {sha256(first).hexdigest()}",flush=True)

if __name__=="__main__": main()
