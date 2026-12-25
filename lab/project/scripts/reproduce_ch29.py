"""Re-evaluate CH29 with the same protocol and compare three artifacts byte for byte."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch29_report.json","ch29_rollouts.jsonl","ch29_summary.csv")

def main():
    env={**os.environ,"ATEN_CPU_CAPABILITY":"avx2","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "PYTHONPATH":str(ROOT/"src")}
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch29.py"),"--output-dir",folder],
                       cwd=ROOT,env=env,check=True)
        for filename in FILES:
            a,b=(ROOT/"artifacts"/filename).read_bytes(),(Path(folder)/filename).read_bytes()
            if a!=b: raise ValueError(f"CH29 replay mismatch: {filename}")
            print("PASS byte-identical",filename,sha256(a).hexdigest(),flush=True)
if __name__=="__main__": main()
