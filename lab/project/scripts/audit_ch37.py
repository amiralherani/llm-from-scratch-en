"""An independent stdlib auditor: BPE from train, the checkpoint bytes, and the metrics notebook."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import unicodedata
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CONFIG_SHA="9393ffc0d018028ad4262fdc149d7b5dd04ba4419bd9297346d7e4cf49390161"


def check(ok,label):
    if not ok: raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def canon(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]


def merge(ids,pair,new):
    result=[]; i=0
    while i<len(ids):
        if i+1<len(ids) and (ids[i],ids[i+1])==pair:
            result.append(new); i+=2
        else:
            result.append(ids[i]); i+=1
    return result


def audit(bundle,output):
    cp=ROOT/"configs/capstone/ch37.json"; cfg=load(cp)
    check(sha(cp.read_bytes())==CONFIG_SHA,"frozen config")
    dm=load(bundle/"data_manifest.json"); report=load(bundle/"report.json")
    tr=load(bundle/"training_report.json"); manifest=load(bundle/"run_manifest.json")
    inf=load(bundle/"inference_report.json")
    for name,h in dm["hashes"].items():
        p=(ROOT/name) if "/" in name else bundle/name
        check(sha(p.read_bytes())==h,"data manifest hash")
    for record in (report,manifest):
        for name,h in record["files"].items():
            check(sha((bundle/name).read_bytes())==h,"bound artifact")
    corpus=rows(ROOT/cfg["data"]["path"]); docs={d["id"]:d for d in corpus}
    groups=sorted({d["group_id"] for d in corpus},
                  key=lambda g:(sha(canon([cfg["data"]["split_seed"],g])),g))
    check(len(docs)==40 and len(groups)==20,"coverage")
    splitgroups=dict(train=set(groups[:14]),val=set(groups[14:17]),test=set(groups[17:]))
    for s,gs in splitgroups.items():
        expected={d["id"] for d in corpus if d["group_id"] in gs}
        check(set(dm["split_group_ids"][s])==gs and set(dm["split_document_ids"][s])==expected
              and Counter(docs[i]["language"] for i in expected)=={"ar":len(gs),"en":len(gs)},"split")
    unique={" ".join(unicodedata.normalize("NFKC",d["text"]).casefold().split()) for d in corpus}
    check(len(unique)==40 and dm["normalized_duplicate_count"]==0,"normalized duplicates")
    check(dm["tokenizer"]["fit_document_ids"]==dm["split_document_ids"]["train"]
          and dm["reserved_test"]["encoded_documents"]==0 and not dm["reserved_test"]["scored"],"reserved ledger")
    # an independent refit from train only.
    data=[list(docs[i]["text"].encode()) for i in dm["split_document_ids"]["train"]]
    merges=[]
    for new in range(259,512):
        c=Counter(p for line in data for p in zip(line,line[1:]))
        pair=min(c,key=lambda p:(-c[p],p))
        check(c[pair]>=2,"fit threshold")
        merges.append(list(pair)); data=[merge(line,pair,new) for line in data]
    tok=load(bundle/"tokenizer.json")
    check(tok["merges"]==merges and tok["vocab_size"]==512,"BPE")
    def encode(text):
        ids=list(text.encode())
        for j,pair in enumerate(merges,259): ids=merge(ids,tuple(pair),j)
        return ids
    enc={}
    for s in ("train","val"):
        ids=dm["split_document_ids"][s]
        counts={i:len(encode(docs[i]["text"])) for i in ids}
        want=dm["encoding_stats"][s]
        check(sum(counts.values())==want["content_tokens"] and
              sum(counts.values())+len(ids)==want["target_tokens"] and
              all(counts[x["id"]]==x["content_tokens"] for x in want["per_document"]),"token targets")
        enc[s]=want["target_tokens"]
    check(enc=={"train":3072,"val":725},"target totals")
    # the CH21 container: reviewing the bytes and the tensors' fingerprint without torch.
    p=bundle/"smoke_terminal.ckpt"; weights={}; counts=Counter()
    check(sha(p.read_bytes())==report["checkpoint_sha256"]==tr["checkpoint_sha256"],"checkpoint")
    with zipfile.ZipFile(p) as z:
        check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"ZIP")
        m=json.loads(z.read("manifest.json")); raw=z.read("metadata.json"); meta=json.loads(raw)
        check(sha(raw)==m["metadata"]["sha256"] and len(raw)==m["metadata"]["nbytes"],"metadata")
        check(meta["binding"]==tr["binding"]==manifest["binding"] and
              meta["cursor"]==tr["cursor"]=={"epoch":2,"next_window":0},"binding/cursor")
        check(meta["engine"]["completed_updates"]==meta["engine"]["attempted_windows"]==14,"engine")
        for t in m["tensors"]:
            raw=z.read(t["member"]); n=math.prod(t["shape"])
            check(sha(raw)==t["sha256"] and len(raw)==t["nbytes"]==n*{"float32":4,"uint8":1}[t["dtype"]],"tensor")
            prefix,name=t["name"].split("/",1); counts[prefix]+=n
            if prefix=="model":
                weights[name]={"shape":t["shape"],"dtype":"torch."+t["dtype"],"sha256":t["sha256"]}
        check(len(z.namelist())==len(m["tensors"])+2 and len(m["tensors"])==61,"members")
    check(len(weights)==20 and counts["model"]==counts["moment1"]==counts["moment2"]==131392
          and sha(canon(weights))==report["model_sha256"]==tr["final_model_sha256"]
          and tr["initial_model_sha256"]!=tr["final_model_sha256"],"model")
    check(tr["test_tokens_encoded"]==tr["test_model_forwards"]==tr["historical_weights_loaded"]==0,"test/history")
    for e,o in enumerate(tr["observations"]):
        check(o["epoch"]==e,"epoch")
        for s,n in enc.items():
            q=o[s]
            check(q["target_count"]==n and math.isclose(q["mean_nll"],q["sum_nll"]/n,abs_tol=1e-12)
                  and math.isclose(q["perplexity"],math.exp(q["mean_nll"]),abs_tol=1e-10)
                  and math.isclose(sum(x["sum_nll"] for x in q["by_language"].values()),q["sum_nll"],abs_tol=1e-8)
                  and sum(x["target_count"] for x in q["by_language"].values())==n,"NLL/PPL")
            b=q["content_bpb"]
            check(math.isclose(b["bits_per_byte"],b["sum_nll"]/math.log(2)/b["utf8_bytes"],abs_tol=1e-12),"BPB")
    check(len(tr["windows"])==14 and sum(x["target_count"] for x in tr["windows"])==6144
          and [x["update"] for x in tr["windows"]]==list(range(1,15))
          and all(not x["skipped"] and x["clipped_grad_norm"]<=1.000001 for x in tr["windows"]),"updates")
    plan=load(bundle/"request_plan.json"); rr=rows(bundle/"runs.jsonl")
    accepted=[]; full=cache=decisions=0
    for r,p in zip(rr,plan,strict=True):
        check(all(r[k]==v for k,v in p.items()),"plan")
        req=r["request"]; ids=[257]+encode(req["prompt"])
        check(ids==r["prompt_ids"],"framing")
        nmax=req["max_new_tokens"]; plen=len(ids)
        if plen+nmax>128:
            check(r["http_status"]==422 and r["response"]["error"]["code"]=="context_limit","rejected")
            continue
        x=r["response"]["result"]; n=len(x["generated_ids"])
        check(r["http_status"]==200 and 1<=n<=nmax and x["prompt_tokens"]==plen and x["generated_tokens"]==n
              and x["forward_calls"]==n and x["forward_token_positions"]==plen+n-1
              and x["peak_cache_bytes"]==512*(plen+n-1) and x["model_sha256"]==report["model_sha256"],"generation")
        accepted.append(x); decisions+=n; full+=n*plen+n*(n-1)//2; cache+=plen+n-1
    check(len(rr)==6 and len(accepted)==4 and accepted[0]==accepted[-1]
          and (decisions,full,cache)==(25,403,172) and [r["cached"] for r in inf["records"]]==accepted,"coverage")
    check(load(bundle/"cli_smoke.json")["response"]["result"]==accepted[0],"CLI parity")
    result={"chapter":37,"status":"PASS","documents":40,"groups":20,"train_only_bpe_merges_verified":253,
            "train_targets":3072,"val_targets":725,"reserved_test_encoded":0,"tensor_members_verified":61,
            "model_parameter_bytes":counts["model"]*4,"model_sha256":report["model_sha256"],
            "optimizer_moment_elements_each":counts["moment1"],"updates":14,"trained_targets":6144,
            "serving_rows":6,"greedy_decisions":25,"full_prefix_positions":403,"cached_positions":172,
            "limitations":"Independent stdlib ledger/BPE/byte audit; no model forward, optimizer replay or quality benchmark."}
    with output.open("x",encoding="utf8") as f: json.dump(result,f,sort_keys=True,indent=2); f.write("\n")
    print("CH37 independent BPE/checkpoint/ledger audit PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--bundle",type=Path,default=ROOT/"artifacts/ch37")
    p.add_argument("--output",type=Path,required=True); a=p.parse_args(); audit(a.bundle,a.output)
