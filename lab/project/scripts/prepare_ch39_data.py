"""Read-only check of frozen CH39 educational data; no model or tokenizer."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
from arabic_llm.ch39_data import ROOT, load_ch39_data

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    d=load_ch39_data(a.root)
    result={"status":"PASS","config_sha256":d.config_sha256,"manifest_sha256":d.manifest_sha256,
            "tokenizer_sha256":d.tokenizer_sha256,**d.audit}
    raw=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    if a.output:
        if a.output.exists():
            raise FileExistsError(a.output)
        a.output.write_text(raw,encoding="utf-8")
    print(raw,end="")
if __name__=="__main__":
    main()
