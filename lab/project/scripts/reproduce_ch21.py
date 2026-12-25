"""Rerun the Chapter 21 experiment and match the report, the log and the checkpoint file exactly."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch21_report.json","ch21_history.csv","ch21_resume.ckpt")

def main():
    original={n:(ROOT/"artifacts"/n).read_bytes() for n in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch21-replay-") as scratch:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch21.py"),"--output-dir",scratch],
                       cwd=ROOT,check=True)
        for name in FILES:
            actual=(Path(scratch)/name).read_bytes()
            if actual!=original[name]:
                raise RuntimeError(f"{name} replay differs; inspect CPU runtime and config")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")

if __name__=="__main__":
    main()
