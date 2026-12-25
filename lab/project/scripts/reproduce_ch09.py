"""Replay the fixed CH09 CPU experiment and verify its JSON report byte by byte."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with TemporaryDirectory(prefix="arabic-llm-ch09-replay-") as directory:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch09.py"),
                        "--output-dir", directory], cwd=ROOT, check=True)
        original = (ROOT / "artifacts/ch09_report.json").read_bytes()
        reproduced = (Path(directory) / "ch09_report.json").read_bytes()
        if original != reproduced:
            raise RuntimeError("CH09 report differs; check environment and PyTorch version")
        print(f"PASS ch09_report.json byte-identical SHA-256={sha256(original).hexdigest()}")


if __name__ == "__main__":
    main()
