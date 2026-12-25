"""CH19: rerun the experiment and compare JSON and CSV byte for byte, without changing the original."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
FILES = ("ch19_report.json", "ch19_history.csv")


def main():
    original = {name: (ROOT/"artifacts"/name).read_bytes() for name in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch19-") as scratch:
        subprocess.run([sys.executable, str(ROOT/"scripts/run_ch19.py"), "--output-dir", scratch],
                       cwd=ROOT, check=True)
        for name in FILES:
            actual = (Path(scratch)/name).read_bytes()
            if original[name] != actual:
                raise RuntimeError(f"{name} replay differs; inspect config and CPU environment")
            print(f"PASS {name} byte-identical SHA-256={sha256(actual).hexdigest()}")


if __name__ == "__main__":
    main()
