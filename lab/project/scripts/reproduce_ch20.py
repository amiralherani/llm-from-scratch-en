"""Rerun the CH20 experiment, and compare the published results byte for byte."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch20_report.json", "ch20_history.csv")


def main():
    original = {name:(ROOT/"artifacts"/name).read_bytes() for name in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch20-") as scratch:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch20.py"),"--output-dir",scratch],
                       cwd=ROOT,check=True)
        for name in FILES:
            actual = (Path(scratch)/name).read_bytes()
            if actual != original[name]:
                raise RuntimeError(f"{name} replay differs; inspect config and environment")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
