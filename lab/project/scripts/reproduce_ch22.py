"""Rerun the CH22 experiment from scratch and compare the report, the logs and the weights exactly."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch22_report.json", "ch22_history.csv", "ch22_epochs.csv",
         "ch22_pretrained.ckpt", "ch22_generations.json")


def main():
    original = {n: (ROOT / "artifacts" / n).read_bytes() for n in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch22-replay-") as scratch:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch22.py"),
                        "--output-dir", scratch], cwd=ROOT, check=True)
        for name in FILES:
            actual = (Path(scratch) / name).read_bytes()
            if actual != original[name]:
                raise RuntimeError(f"{name} replay differs; inspect CPU runtime and config")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
