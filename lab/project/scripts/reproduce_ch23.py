"""Retrain CH23 exactly, without any tokenizing or evaluation of test."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch23_train_report.json", "ch23_history.csv", "ch23_epochs.csv",
         "ch23_pretrained.ckpt", "ch23_generations.json")

def main():
    report = json.loads((ROOT / "artifacts" / FILES[0]).read_bytes())
    terminal = report["terminal_checkpoint"] is not None
    names = (*FILES, *(("ch23_terminal.ckpt",) if terminal else ()))
    original = {n: (ROOT / "artifacts" / n).read_bytes() for n in names}
    with TemporaryDirectory(prefix="arabic-llm-ch23-replay-") as scratch:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch23.py"),
                        "--output-dir", scratch], cwd=ROOT, check=True)
        for name in names:
            actual = (Path(scratch) / name).read_bytes()
            if actual != original[name]:
                raise RuntimeError(f"{name} replay differs; inspect CPU runtime and config")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")
        if (Path(scratch) / "ch23_terminal.ckpt").exists() != terminal:
            raise RuntimeError("terminal checkpoint presence differs")

if __name__ == "__main__":
    main()
