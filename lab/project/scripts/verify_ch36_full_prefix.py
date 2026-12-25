"""An independent greedy reference without a cache for all the requests accepted over HTTP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import run_ch35
from verify_ch35_full_prefix import direct_greedy
from arabic_llm.sft_checkpoint import model_digest

ROOT=Path(__file__).resolve().parents[1]


def verify(artifacts,output):
    cfg=json.loads((ROOT/"configs/inference/ch36.json").read_bytes())
    report=json.loads((artifacts/"ch36_report.json").read_bytes())
    path=artifacts/"ch36_runs.jsonl"
    assert sha256(path.read_bytes()).hexdigest()==report["runs_sha256"]
    data=[json.loads(x) for x in (ROOT/cfg["references"]["requests"]["path"]).read_text(encoding="utf8").splitlines()]
    logs=[json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    model,_,tok=run_ch35.prepare_model(run_ch35.load_config())
    before=model_digest(model)
    assert before==cfg["model"]["model_sha256"]
    records=[]; rejects=[]
    for row,source in zip(logs,data,strict=True):
        req=source["request"]
        assert req==row["request"]
        # assembling CH24 by hand, without using frame_prompt or the service path.
        prompt=[tok.BOS_ID]+tok.encode("[user]\n")+tok.encode(req["prompt"])+[tok.EOS_ID]+tok.encode("[assistant]\n")
        assert prompt==row["prompt_ids"] and len(prompt)==source["expected_prompt_tokens"]
        p,k=len(prompt),req["max_new_tokens"]
        if p+k>128:
            assert row["http_status"]==422 and "result" not in row["response"]
            rejects.append(req["request_id"]); continue
        got=direct_greedy(model,tok,prompt,k)
        actual=row["response"]["result"]
        assert all(got[key]==actual[key] for key in ("generated_ids","text","utf8_valid","stop_reason","forward_calls"))
        n=len(got["generated_ids"])
        assert got["forward_token_positions"]==n*p+n*(n-1)//2
        assert actual["forward_token_positions"]==p+n-1
        records.append({"id":req["request_id"],"decisions":n,
                        "full_positions":got["forward_token_positions"],
                        "cached_positions":actual["forward_token_positions"],
                        "min_logit_margin":got["minimum_top1_top2_logit_margin"]})
    assert len(records)==8 and len(rejects)==2 and model_digest(model)==before
    result={"chapter":36,"status":"PASS","model_sha256":before,"accepted_rows":8,
            "rejected_ids":rejects,"greedy_decisions":sum(r["decisions"] for r in records),
            "full_prefix_positions":sum(r["full_positions"] for r in records),
            "cached_positions":sum(r["cached_positions"] for r in records),
            "minimum_top1_top2_logit_margin":min(r["min_logit_margin"] for r in records),
            "records":records,"limitations":"Shared frozen model/tokenizer; independent full-prefix argmax, not answer quality."}
    with output.open("x",encoding="utf8") as f:
        json.dump(result,f,sort_keys=True,indent=2); f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); verify(a.artifacts,a.output)
