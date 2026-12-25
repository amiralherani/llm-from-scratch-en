"""Retrain CH25 and compare the five artifacts byte for byte, without evaluating test."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch25_report.json", "ch25_history.csv", "ch25_epochs.csv",
         "ch25_sft.ckpt", "ch25_generations.json")

def main():
    expected = {name: (ROOT / "artifacts" / name).read_bytes() for name in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch25-replay-") as scratch:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch25.py"),
                        "--output-dir", scratch], cwd=ROOT, check=True)
        for name in FILES:
            actual = (Path(scratch) / name).read_bytes()
            if actual != expected[name]:
                raise RuntimeError(f"{name} replay differs: inspect CPU runtime and frozen config")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")

if __name__ == "__main__":
    main()
