"""Recompute Chapter 4's report from the frozen assets in a separate process."""
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with TemporaryDirectory(prefix="arabic-llm-ch04-replay-") as temp:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch04.py"),
                        "--output-dir", temp], check=True, cwd=ROOT)
        original = (ROOT / "artifacts/ch04_report.json").read_bytes()
        reproduced = (Path(temp) / "ch04_report.json").read_bytes()
        if original != reproduced:
            raise RuntimeError("CH04 report differs; check Python/PyTorch environment")
        print("PASS: byte-identical CH04 report")
        print(f"SHA-256={hashlib.sha256(original).hexdigest()}")


if __name__ == "__main__":
    main()
