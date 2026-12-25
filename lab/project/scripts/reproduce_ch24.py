"""Rerun the CH24 checks in a separate process and compare the files byte for byte."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
FILES=("ch24_report.json","ch24_chat_template.json","ch24_train_encodings.jsonl",
       "ch24_val_encodings.jsonl","ch24_test_encodings.jsonl")

def main():
    prior={n:(ROOT/"artifacts"/n).read_bytes() for n in FILES}
    with TemporaryDirectory(prefix="arabic-llm-ch24-replay-") as temp:
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch24.py"),"--output-dir",temp],
                       cwd=ROOT,check=True)
        for n in FILES:
            current=(Path(temp)/n).read_bytes()
            if current!=prior[n]:
                raise RuntimeError(f"{n}: replay differs")
            print(f"PASS {n} byte-identical SHA-256={sha256(current).hexdigest()}")

if __name__=="__main__":
    main()
