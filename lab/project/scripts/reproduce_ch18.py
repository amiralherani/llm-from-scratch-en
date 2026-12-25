"""CH18: regenerate and byte-compare the deterministic experiment report."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    original = (ROOT/"artifacts/ch18_report.json").read_bytes()
    with TemporaryDirectory(prefix="arabic-llm-ch18-") as scratch:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch18.py"),
                        "--output-dir",scratch],cwd=ROOT,check=True)
        actual = (Path(scratch)/"ch18_report.json").read_bytes()
    if original != actual:
        raise RuntimeError("CH18 report replay differs; inspect config and CPU environment")
    print(f"PASS ch18_report.json byte-identical SHA-256={sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
