"""An independent full-prefix reference for the restored CH37 weight, not passing through the Cache or the sampler."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from arabic_llm.capstone_data import prepare_capstone_data
from arabic_llm.capstone_train import build_plan,restore_smoke
from arabic_llm.sft_checkpoint import model_digest
from verify_ch35_full_prefix import direct_greedy

ROOT=Path(__file__).resolve().parents[1]


def verify(bundle,output):
    report=json.loads((bundle/"report.json").read_bytes())
    rows=[json.loads(l) for l in (bundle/"runs.jsonl").read_text(encoding="utf8").splitlines()]
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    with TemporaryDirectory() as t:
        prepared=prepare_capstone_data(Path(t),root=ROOT)
        plan=build_plan(prepared)
        restored=restore_smoke(plan,bundle/"smoke_terminal.ckpt",
                               expected_sha256=report["checkpoint_sha256"])
        model,tok=restored.engine.model,prepared.tokenizer
        before=model_digest(model)
        assert before==report["model_sha256"]
        results=[]; rejected=[]
        for row in rows:
            request=row["request"]; ids=[tok.BOS_ID]+tok.encode(request["prompt"])
            assert ids==row["prompt_ids"]; p,k=len(ids),request["max_new_tokens"]
            if p+k>128:
                assert row["http_status"]==422 and "result" not in row["response"]
                rejected.append(request["request_id"]); continue
            result=direct_greedy(model,tok,ids,k)
            got=row["response"]["result"]
            assert all(result[j]==got[j] for j in ("generated_ids","stop_reason","text","utf8_valid","forward_calls"))
            n=len(result["generated_ids"])
            assert result["forward_token_positions"]==n*p+n*(n-1)//2
            results.append({"id":request["request_id"],"decisions":n,"full_positions":result["forward_token_positions"],
                            "cached_positions":got["forward_token_positions"],"min_margin":result["minimum_top1_top2_logit_margin"]})
        # an independent NLL reference: we go over each segment alone, without padding or packing,
        # FP64 logsumexp and picking the target directly. We do not read test.
        train_report=json.loads((bundle/"training_report.json").read_bytes())
        nll={}
        with torch.inference_mode():
            for split,ds in (("train",plan.train),("val",plan.val)):
                parts=[]; count=0; segments=0
                for row in ds.rows:
                    for seg in row.segments:
                        x=torch.tensor([seg.input_ids],dtype=torch.long)
                        y=torch.tensor(seg.labels,dtype=torch.long)
                        logits=model(x,segment_ids=torch.zeros_like(x),
                                     position_ids=torch.arange(x.shape[1])[None,:],
                                     valid_mask=torch.ones_like(x,dtype=torch.bool))[0].double()
                        assert logits.shape==(len(y),512)
                        costs=torch.logsumexp(logits,dim=-1)-logits[torch.arange(len(y)),y]
                        parts.extend(costs.tolist()); count+=len(y); segments+=1
                expected=train_report["observations"][-1][split]
                mean=math.fsum(parts)/count
                delta=abs(mean-expected["mean_nll"])
                assert count==expected["target_count"] and delta<=1e-6
                nll[split]={"targets":count,"segments":segments,"standalone_fp64_mean_nll":mean,
                            "logged_mean_nll":expected["mean_nll"],"abs_difference":delta}
        assert model_digest(model)==before and len(results)==4 and len(rejected)==2
    result={"chapter":37,"status":"PASS","model_sha256":before,"records":results,"rejected_ids":rejected,
            "greedy_decisions":sum(r["decisions"] for r in results),"full_prefix_positions":sum(r["full_positions"] for r in results),
            "cached_positions":sum(r["cached_positions"] for r in results),"minimum_logit_margin":min(r["min_margin"] for r in results),
            "final_nll_oracle":nll,"limitations":"Shared restored model/tokenizer; independent full-prefix argmax and standalone FP64 NLL for train/val; no quality claim."}
    with output.open("x",encoding="utf8") as f: json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--bundle",type=Path,default=ROOT/"artifacts/ch37")
    p.add_argument("--output",type=Path,required=True); a=p.parse_args(); verify(a.bundle,a.output)
