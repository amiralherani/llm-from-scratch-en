"""Rerun the CH03 experiment in a separate process and compare the results file byte for byte."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    with tempfile.TemporaryDirectory(prefix="arabic-llm-ch03-replay-") as folder:
        dest = Path(folder)
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch03.py"),
                        "--output-dir", str(dest)], check=True, cwd=ROOT)
        a = (ROOT / "artifacts/ch03_report.json").read_bytes()
        b = (dest / "ch03_report.json").read_bytes()
        if a != b:
            raise RuntimeError("CH03 report differs; check Python/PyTorch/device and environment")
        print("PASS: byte-identical report in same tested CPU environment")
        print(f"SHA-256={hashlib.sha256(a).hexdigest()}")

if __name__ == "__main__":
    main()
