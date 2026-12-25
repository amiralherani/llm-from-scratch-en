"""Rebuild CH02 into a temporary directory and compare stable bytes."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix='arabic-llm-ch02-replay-') as folder:
        fresh = Path(folder)
        cmd = [
            sys.executable, str(ROOT / 'scripts/run_ch02.py'),
            '--corpus', str(ROOT / 'data/ch02/corpus.jsonl'),
            '--output-dir', str(fresh / 'artifacts'),
            '--prepared-dir', str(fresh / 'prepared'),
        ]
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        mappings = [
            (ROOT / 'artifacts' / name, fresh / 'artifacts' / name)
            for name in ('tokenizer_ch02.json', 'ch02_report.json', 'ch02_metrics.csv')
        ] + [
            (ROOT / 'data/ch02/prepared' / name, fresh / 'prepared' / name)
            for name in ('train.jsonl', 'val.jsonl', 'test.jsonl', 'manifest.json')
        ]
        for original, reproduced in mappings:
            data = original.read_bytes()
            assert data == reproduced.read_bytes(), f'mismatch: {original.name}'
            print(f'{original.name}: byte-identical SHA-256={hashlib.sha256(data).hexdigest()}')
        print(f'PASS: {len(mappings)} deterministic files rebuilt from raw corpus')


if __name__ == '__main__':
    main()
