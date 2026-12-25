"""Rerun the CH10 experiment and compare the JSON report byte for byte."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with TemporaryDirectory(prefix="arabic-llm-ch10-replay-") as directory:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch10.py"),
                        "--output-dir", directory], cwd=ROOT, check=True)
        original = (ROOT / "artifacts/ch10_report.json").read_bytes()
        reproduced = (Path(directory) / "ch10_report.json").read_bytes()
        if original != reproduced:
            raise RuntimeError("CH10 report differs; check environment and PyTorch version")
        print(f"PASS ch10_report.json byte-identical SHA-256={sha256(original).hexdigest()}")


if __name__ == "__main__":
    main()
