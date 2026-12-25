"""Freeze before baseline evaluation, then align CH38 by SFT → DPO."""
from pathlib import Path
import argparse
from arabic_llm.ch39_train import ROOT, freeze_config, run_alignment

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    if args.freeze_only:
        if args.output_dir or args.baseline:
            p.error("--freeze-only conflicts with training arguments")
        print("training_config_sha256="+freeze_config(args.root))
    else:
        output=args.output_dir or args.root/"artifacts/ch39"
        result=run_alignment(output,args.root,args.baseline)
        print(f"PASS CH39 SFT={result['sft']['successful_updates']} DPO={result['dpo']['successful_updates']}")

if __name__=="__main__":
    main()
