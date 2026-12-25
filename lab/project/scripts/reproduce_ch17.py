"""Rerun the CH17 numeric tests and match the bytes; the timing varies and is not part of the match."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory(prefix="arabic-llm-ch17-replay-") as directory:
        subprocess.run([sys.executable, str(ROOT / "scripts/run_ch17.py"), "--skip-timing",
                        "--output-dir", directory], cwd=ROOT, check=True)
        name = "ch17_report.json"
        expected = (ROOT / "artifacts" / name).read_bytes()
        observed = (Path(directory) / name).read_bytes()
        if expected != observed:
            raise RuntimeError(f"{name} differs; check PyTorch and execution environment")
        print(f"PASS {name} byte-identical SHA-256={sha256(expected).hexdigest()}", flush=True)
        print("Timing is not byte-compared; run scripts/run_ch17.py --timing-only --output-dir <fresh-dir> to measure again.", flush=True)


if __name__ == "__main__":
    main()
