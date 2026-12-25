"""Rerun the CH16 experiment in a temporary folder and compare the given output paths byte for byte."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch16_report.json","ch16_ablation_history.csv")


def main():
    with TemporaryDirectory(prefix="arabic-llm-ch16-replay-") as directory:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch16.py"),"--output-dir",directory],cwd=ROOT,check=True)
        for name in FILES:
            original=(ROOT/"artifacts"/name).read_bytes()
            reproduced=(Path(directory)/name).read_bytes()
            if original!=reproduced:
                raise RuntimeError(f"{name} differs; check environment and PyTorch version")
            print(f"PASS {name} byte-identical SHA-256={sha256(original).hexdigest()}",flush=True)


if __name__=="__main__":
    main()
