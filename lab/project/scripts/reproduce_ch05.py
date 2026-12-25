"""Repeat the fixed CH05 experiment and compare raw weights and JSON bytes."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FILES = ("bigram_weights.f32", "bigram_checkpoint.json", "ch05_report.json")


def main():
    with TemporaryDirectory(prefix="arabic-llm-ch05-replay-") as directory:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch05.py"),
                        "--output-dir", directory], cwd=ROOT, check=True)
        for name in FILES:
            original = (ROOT / "artifacts/ch05" / name).read_bytes()
            reproduced = (Path(directory) / name).read_bytes()
            if original != reproduced:
                raise RuntimeError(f"{name} differs; check environment and PyTorch version")
            print(f"PASS {name} byte-identical SHA-256={sha256(original).hexdigest()}")


if __name__ == "__main__":
    main()
