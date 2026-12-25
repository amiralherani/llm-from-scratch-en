"""Building the CH38 data in a new folder: split first, then BPE on train only."""
from pathlib import Path
import argparse
import json
from arabic_llm.ch38_data import prepare_ch38_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True, type=Path)
    args = p.parse_args()
    result = prepare_ch38_data(args.output_dir)
    doc = json.loads(result.manifest_path.read_text(encoding='utf-8'))
    print(json.dumps({k:doc[k] for k in ('tokenizer','parameter_budget','reserved_test')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
