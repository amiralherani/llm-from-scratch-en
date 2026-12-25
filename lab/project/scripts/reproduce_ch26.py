"""Retrain CH26 and compare its five artifacts byte for byte, without evaluating test."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch26_report.json","ch26_history.csv","ch26_epochs.csv","ch26_dpo.ckpt","ch26_generations.json")

def main():
    expected={name:(ROOT/"artifacts"/name).read_bytes() for name in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch26-replay-") as scratch:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch26.py"),"--output-dir",scratch],
                       cwd=ROOT,check=True)
        for name in FILES:
            actual=(Path(scratch)/name).read_bytes()
            if actual!=expected[name]:
                raise RuntimeError(f"{name} replay differs: inspect CPU runtime and frozen config")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")

if __name__=="__main__":
    main()
