"""CH32 independent standard-library audit: raw packed bytes, scalar oracle and val rows."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import struct
import zipfile
import audit_ch31 as ch31
import audit_ch30 as ch30
from audit_ch22 import ROOT, canonical, csv_rows, load, meta, parse, require, sha, verify_meta, close
from audit_ch25 import eq
from audit_ch24 import read_jsonl

CONFIG=ROOT/"configs/inference/ch32.json"
CONFIG_SHA="415d00e46284292318d2c24f61f4a402fc6111ebf7b4799e34334185ef55a742"
ROW32=(ch31.ROW31-{"oracle_max_abs_logit_error","oracle_max_scaled_logit_error","oracle_logits_compared"}) | {
    "variant","same_generated_ids","same_stop_reason","same_reward","trace_full_calls","trace_full_positions",
    "trace_cached_calls","trace_cached_positions","trace_logits_compared","trace_rows_compared","trace_top1_matches",
    "trace_error_sse","trace_max_abs_error","cache_max_abs_error","cache_max_scaled_error"}
MAX_FP32=struct.unpack("<f",bytes.fromhex("ffff7f7f"))[0]
MIN_FP32=2.0**-149

def check_protocol(cfg):
    eq(sha(CONFIG.read_bytes()),CONFIG_SHA,"CH32 fixed protocol")
    eq([cfg[k] for k in ("chapter","version","format","split","device","dtype","threads")],
       [32,1,"arabic_llm.quantized_weight_experiment","val","cpu","float32",1],"CH32 protocol identity")
    eq(cfg["variants"],[dict(name="int8",bits=8,group_size=32),dict(name="int4",bits=4,group_size=32)],"frozen configurations")
    eq(cfg["budget"],dict(new_rollouts=336,rollouts_per_variant=168,fixed_traces_per_variant=168,model_updates=0,test_model_evaluations=0),"budget")
    eq([cfg["oracle"]["cache_atol"],cfg["oracle"]["cache_rtol"]],[3e-5,1e-5],"cache tolerance")
    ch30.refs_checked(cfg["references"])
    prior=load(ROOT/cfg["references"]["ch31_config"]["path"])
    eq(sha((ROOT/cfg["references"]["ch31_config"]["path"]).read_bytes()),ch31.CONFIG_SHA,"CH31 protocol hash")
    for k in ("device","dtype","threads","split","prompt_count","max_new_tokens","seed","model","model_sha256","modes","handoff"):
        eq(cfg[k],prior[k],f"inherited {k}")
    old=ch31.audit(ROOT/"artifacts")  # explicitly val-only, not CH29 audit.
    eq(old,load(ROOT/cfg["references"]["ch31_audit"]["path"]),"prior independent audit")
    return load(ROOT/cfg["references"]["ch31_report"]["path"])

def read_container(path):
    """Parse canonical CH21 raw ZIP independent of PyTorch."""
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        eq(len(names),len(set(names)),"unique container members")
        eq(z.testzip(),None,"CRC")
        require(all(i.compress_type==zipfile.ZIP_STORED and not i.flag_bits&1 for i in z.infolist()),"uncompressed raw tensor entries")
        mf_raw=z.read("manifest.json")
        mf=parse(mf_raw)
        require(canonical(mf)==mf_raw,"canonical manifest JSON")
        eq([mf["format"],mf["version"],mf["byte_order"]],["arabic_llm.training_checkpoint",1,"little"],"container contract")
        md_raw=z.read("metadata.json")
        md=parse(md_raw)
        require(canonical(md)==md_raw,"canonical metadata JSON")
        eq(mf["metadata"],{"sha256":sha(md_raw),"nbytes":len(md_raw)},"metadata checksum")
        tensors={}
        for i,d in enumerate(mf["tensors"]):
            eq(set(d),{"name","member","shape","dtype","nbytes","sha256"},"tensor descriptor")
            eq(d["member"],f"tensor-{i:06d}.bin","ordered raw member")
            require(d["name"] not in tensors and d["dtype"] in ("float32","uint8"),"unique typed tensor")
            require(type(d["shape"]) is list and 1<=len(d["shape"])<=3 and all(type(s) is int and s>0 for s in d["shape"]),"valid checkpoint shapes")
            raw=z.read(d["member"])
            eq(len(raw),math.prod(d["shape"])*(4 if d["dtype"]=="float32" else 1),"shape-derived payload bytes")
            eq([len(raw),sha(raw)],[d["nbytes"],d["sha256"]],"payload size and digest")
            tensors[d["name"]]=(d,raw)
        eq(sorted(tensors),list(tensors),"canonical tensor order")
        eq(set(names),{"manifest.json","metadata.json"}|{d["member"] for d,_ in tensors.values()},"complete member inventory")
        return md,tensors

def fp32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]

def quant_scalar(values,bits):
    """Independent Python scalar rounding including upward FP32 scale correction."""
    qmax=(1<<(bits-1))-1
    m=max(abs(v) for v in values)
    s=fp32(max(m/qmax,MIN_FP32) if m else 1.0)
    if s*qmax<m:
        u=struct.unpack("<I",struct.pack("<f",s))[0]
        s=struct.unpack("<f",struct.pack("<I",u+1))[0]
    require(math.isfinite(s) and s>0 and s*qmax>=m,"scale covers group")
    quant=[min(qmax,max(-qmax,round(x/s)))+qmax for x in values]
    rebuilt=[fp32(min(MAX_FP32,max(-MAX_FP32,(q-qmax)*s))) for q in quant]
    return s,quant,rebuilt

def source_raw(cfg):
    source_path=ROOT/cfg["references"]["grpo_checkpoint"]["path"]
    md,ts=read_container(source_path)
    source={}
    for name,(d,raw) in ts.items():
        require(name.startswith("model/") and d["dtype"]=="float32","source weights only")
        source[name[6:]]=(d["shape"],raw)
    digest=sha(canonical({name:{"shape":shape,"dtype":"torch.float32","sha256":sha(raw)} for name,(shape,raw) in source.items()}))
    eq(digest,cfg["model_sha256"],"source raw weights")
    return md["binding"]["model_config"],source

def check_quantized(path,v,cfg,source_config,source):
    md,ts=read_container(path)
    bits,g=v["bits"],v["group_size"]
    expected={"format":"arabic_llm.quantized_weights","version":1,"kind":"quantized_weights_only","resumable":False,
              "bits":bits,"group_size":g,"source_checkpoint_sha256":cfg["references"]["grpo_checkpoint"]["sha256"],
              "source_model_sha256":cfg["model_sha256"],"model_config":source_config,
              "tokenizer_sha256":source_config["tokenizer_sha256"],
              "architecture":{"base":10000.0,"eps":1e-5,"backend":"sdpa_math","dtype":"float32"}}
    eq(set(md),set(expected)|{"stats","quantized_payload_sha256","reconstructed_model_sha256"},"metadata schema")
    eq({k:md[k] for k in expected},expected,"binding")
    stats=dict.fromkeys(("original_parameter_count","original_fp32_bytes","quantized_matrix_count","passthrough_tensor_count",
                         "quantized_parameters","passthrough_parameters","padding_values","code_bytes","scale_bytes","passthrough_bytes"),0)
    errors={}
    rebuilt={}
    keys=set()
    for name,(shape,raw) in source.items():
        n=math.prod(shape)
        stats["original_parameter_count"]+=n
        stats["original_fp32_bytes"]+=4*n
        if len(shape)==1:
            k="fp32/"+name
            keys.add(k)
            d,b=ts[k]
            require(d["shape"]==shape and d["dtype"]=="float32" and b==raw,"bitwise FP32 passthrough")
            new=b
            stats["passthrough_parameters"]+=n
            stats["passthrough_tensor_count"]+=1
            stats["passthrough_bytes"]+=len(b)
        else:
            eq(len(shape),2,"quantized matrices only")
            rows,cols=shape
            groups=(cols+g-1)//g
            ck,sk="codes/"+name,"scales/"+name
            keys.update((ck,sk))
            cd,cr=ts[ck]
            sd,sr=ts[sk]
            units=g if bits==8 else g//2
            eq([cd["shape"],cd["dtype"]],[[rows,groups,units],"uint8"],"physical code shape")
            eq([sd["shape"],sd["dtype"]],[[rows,groups],"float32"],"scale shape")
            values=struct.unpack("<"+"f"*n,raw)
            out=[]
            for r in range(rows):
                for j in range(groups):
                    idx=r*groups+j
                    start=r*cols+j*g
                    valid=min(g,cols-j*g)
                    group=values[start:start+valid]+(0.0,)*(g-valid)
                    s,codes,recon=quant_scalar(group,bits)
                    require(sr[idx*4:(idx+1)*4]==struct.pack("<f",s),"scalar expected scale")
                    packed=bytes(codes) if bits==8 else bytes(codes[k]|(codes[k+1]<<4) for k in range(0,g,2))
                    require(cr[idx*units:(idx+1)*units]==packed,"scalar expected packed bytes/nibbles/padding")
                    out.extend(recon[:valid])
            new=struct.pack("<"+"f"*n,*out)
            stats["quantized_matrix_count"]+=1
            stats["quantized_parameters"]+=n
            stats["padding_values"]+=rows*(groups*g-cols)
            stats["code_bytes"]+=len(cr)
            stats["scale_bytes"]+=len(sr)
        rebuilt[name]={"shape":shape,"dtype":"torch.float32","sha256":sha(new)}
        delta=[abs(a[0]-b[0]) for a,b in zip(struct.iter_unpack("<f",raw),struct.iter_unpack("<f",new))]
        sse=math.fsum(e*e for e in delta)
        errors[name]={"name":name,"shape":shape,"parameters":n,"quantized":len(shape)==2,
                      "max_abs_error":max(delta),"squared_error_sum":sse,"rmse":math.sqrt(sse/n)}
    eq(set(ts),keys,"no redundant FP32 matrix copies or extra tensors")
    stats["payload_bytes"]=sum(stats[k] for k in ("code_bytes","scale_bytes","passthrough_bytes"))
    eq(stats["payload_bytes"],sum(len(raw) for _,raw in ts.values()),"actual packed tensor payload bytes")
    stats["compression_ratio"]=stats["original_fp32_bytes"]/stats["payload_bytes"]
    eq(md["stats"],stats,"recomputed physical bytes and parameter counts")
    qhash=sha(canonical({name:{"shape":d["shape"],"dtype":"torch."+d["dtype"],"sha256":sha(raw)} for name,(d,raw) in ts.items()}))
    eq(md["quantized_payload_sha256"],qhash,"quantized bytes digest")
    eq(md["reconstructed_model_sha256"],sha(canonical(rebuilt)),"scalar reconstructed full model bytes")
    all_sse=math.fsum(e["squared_error_sum"] for e in errors.values())
    return md,errors,{"parameters":stats["original_parameter_count"],
                      "max_abs_error":max(e["max_abs_error"] for e in errors.values()),
                      "squared_error_sum":all_sse,"rmse":math.sqrt(all_sse/stats["original_parameter_count"])}

def validate_rows(rows,old,cfg):
    eq(len(rows),336,"total dynamic rollout rows")
    eq([(r["variant"],r["mode"],r["id"],r["sample_index"]) for r in rows],
       [(v["name"],r["mode"],r["id"],r["sample_index"]) for v in cfg["variants"] for r in old],"paired ordered val coverage")
    records={r["id"]:r for r in read_jsonl(ROOT/"data/ch27/val.jsonl")}
    table=ch30.vocab_bytes()
    b=2*cfg["model"]["n_layers"]*cfg["model"]["n_kv_heads"]*cfg["model"]["head_dim"]*cfg["model"]["dtype_bytes"]
    unchanged=("model","split","id","group_id","language","operation","operands","expected","method","sample_index","seed",
               "temperature","top_k","top_p","mode","prompt_ids")
    for row,pre in zip(rows,old*len(cfg["variants"])):
        eq(set(row),ROW32,"row schema")
        eq({k:row[k] for k in unchanged},{k:pre[k] for k in unchanged},"paired historical prompt/mode")
        rec=records[row["id"]]
        n=ch30.raw_reward(row,rec,pre["prompt_ids"],table,cfg["max_new_tokens"],cfg["model"]["context_length"],display=True)
        p=len(pre["prompt_ids"])
        full=n*p+n*(n-1)//2
        eq([row[k] for k in ("forward_calls","full_prefix_token_positions","forward_token_positions","prefill_token_positions",
                             "decode_token_positions","peak_cache_bytes")],[n,full,p+n-1,p,n-1,b*(p+n-1)],"generated work")
        for k,f in (("same_generated_ids","generated_ids"),("same_stop_reason","stop_reason"),("same_reward","reward")):
            require(type(row[k]) is bool,"boolean comparison field")
            eq(row[k],row[f]==pre[f],"paired "+k)
        # Trace follows frozen historical completion, not divergent quantized output.
        oldn=len(pre["generated_ids"])
        trace_positions=p+oldn-1
        eq([row[k] for k in ("trace_full_calls","trace_full_positions","trace_cached_calls","trace_cached_positions",
                             "trace_rows_compared","trace_logits_compared")],
           [oldn,p*oldn+oldn*(oldn-1)//2,oldn,trace_positions,trace_positions,trace_positions*cfg["model"]["vocab_size"]],
           "fixed trace coverage")
        require(type(row["trace_top1_matches"]) is int and 0<=row["trace_top1_matches"]<=trace_positions,"valid top1 count")
        for k in ("trace_error_sse","trace_max_abs_error","cache_max_abs_error","cache_max_scaled_error"):
            require(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0,"finite diagnostic "+k)
        require(row["cache_max_scaled_error"]<=1,"reported cache parity")
        require(row["trace_max_abs_error"]**2<=row["trace_error_sse"]+1e-12
                and row["trace_error_sse"]<=row["trace_logits_compared"]*row["trace_max_abs_error"]**2+1e-12,"SSE bounds")
    return True

def aggregation(rows):
    sums=("forward_calls","forward_token_positions","full_prefix_token_positions","prefill_token_positions","decode_token_positions",
          "trace_full_calls","trace_full_positions","trace_cached_calls","trace_cached_positions","trace_logits_compared",
          "trace_rows_compared","trace_top1_matches","same_generated_ids","same_stop_reason","same_reward")
    result={k:sum(r[k] for r in rows) for k in sums}
    for k in ("peak_cache_bytes","trace_max_abs_error","cache_max_abs_error","cache_max_scaled_error"):
        result[k]=max(r[k] for r in rows)
    result["trace_error_sse"]=math.fsum(r["trace_error_sse"] for r in rows)
    result["trace_rmse"]=math.sqrt(result["trace_error_sse"]/result["trace_logits_compared"])
    result["trace_top1_agreement"]=result["trace_top1_matches"]/result["trace_rows_compared"]
    return result

def audit(artifacts):
    cfg=load(CONFIG)
    old_report=check_protocol(cfg)
    report=load(artifacts/"ch32_report.json")
    eq([report[k] for k in ("chapter","status","config","config_sha256")],[32,"PASS",cfg,CONFIG_SHA],"report protocol")
    eq(report["source_model"],old_report["model"],"inherited model")
    eq(report["data"],old_report["data"],"inherited val")
    eq(report["environment"],old_report["environment"],"inherited environment")
    eq([report[k] for k in ("source_checkpoint_unchanged","torch_rng_unchanged","python_rng_unchanged")],[True]*3,"source guards")
    eq(report["original_model_sha256_after"],cfg["model_sha256"],"source weight digest")
    eq(set(report["artifacts"]),{"ch32_rollouts.jsonl","ch32_summary.csv","ch32_int8.ckpt","ch32_int4.ckpt"},"artifact inventory")
    for name,expected in report["artifacts"].items():
        verify_meta(artifacts/name,expected)
    rows=read_jsonl(artifacts/"ch32_rollouts.jsonl")
    old=read_jsonl(ROOT/cfg["references"]["ch31_rollouts"]["path"])
    validate_rows(rows,old,cfg)
    source_config,source=source_raw(cfg)
    variants={}
    modes=[]
    eq(set(report["variants"]),{v["name"] for v in cfg["variants"]},"complete compared variants")
    for v in cfg["variants"]:
        name=v["name"]
        path=artifacts/f"ch32_{name}.ckpt"
        md,errors,weight_totals=check_quantized(path,v,cfg,source_config,source)
        vr=report["variants"][name]
        eq(vr["metadata"],md,"packed metadata")
        eq(vr["checkpoint"],meta(path),"packed file")
        eq([vr[k] for k in ("variant","bits","group_size")],[name,v["bits"],v["group_size"]],"quant variant")
        eq(vr["runtime_fp32_parameter_bytes"],cfg["model"]["parameters"]*4,"full FP32 runtime weights")
        eq(vr["source_checkpoint_file_ratio"],meta(ROOT/cfg["references"]["grpo_checkpoint"]["path"])["bytes"]/path.stat().st_size,"physical file ratio")
        w=vr["weight_error"]
        eq(w["parameters"],weight_totals["parameters"],"weight count")
        for k in ("max_abs_error","squared_error_sum","rmse"):
            close(w[k],weight_totals[k],"independent scalar weight "+k)
        eq(len(w["tensors"]),len(errors),"weight stats count")
        eq({e["name"] for e in w["tensors"]},set(errors),"weight stats keys")
        for e in w["tensors"]:
            truth=errors[e["name"]]
            eq({k:e[k] for k in ("name","shape","parameters","quantized")},{k:truth[k] for k in ("name","shape","parameters","quantized")},"tensor weight stats")
            for k in ("max_abs_error","squared_error_sum","rmse"):
                close(e[k],truth[k],"tensor scalar weight "+k)
        sub=[r for r in rows if r["variant"]==name]
        agg=aggregation(sub)
        eq(vr["aggregate"],agg,"recomputed variant aggregate")
        eq([vr["rollouts"],vr["correct"]],[len(sub),sum(r["reward"] for r in sub)],"variant reward count")
        variants[name]={"checkpoint":meta(path),"metadata":md,"independent_weight_error":weight_totals,
                        "aggregate":agg,"correct":vr["correct"],"rollouts":len(sub)}
        for m in ch30.summaries(sub,cfg):
            group=[r for r in sub if r["mode"]==m["mode"]]
            ag=aggregation(group)
            m["forward_token_positions_per_completion"]=ag["forward_token_positions"]/len(group)
            modes.append({"variant":name,**m,**ag})
    eq(report["summaries"],modes,"mode summaries")
    eq(csv_rows(artifacts/"ch32_summary.csv"),modes,"CSV summary fields")
    budget={"rollouts":len(rows),"model_updates":0,"test_model_evaluations":0,"baseline_rollouts_reused":len(old),
            "generation_forward_calls":sum(r["forward_calls"] for r in rows),
            "generation_forward_positions":sum(r["forward_token_positions"] for r in rows),
            "fixed_trace_baseline_full_calls":sum(r["trace_full_calls"] for r in rows),
            "fixed_trace_baseline_full_positions":sum(r["trace_full_positions"] for r in rows),
            "fixed_trace_quantized_full_calls":sum(r["trace_full_calls"] for r in rows),
            "fixed_trace_quantized_full_positions":sum(r["trace_full_positions"] for r in rows),
            "fixed_trace_quantized_cached_calls":sum(r["trace_cached_calls"] for r in rows),
            "fixed_trace_quantized_cached_positions":sum(r["trace_cached_positions"] for r in rows),
            "fixed_trace_logit_comparisons":sum(r["trace_logits_compared"] for r in rows)}
    eq(report["budget"],budget,"all trace/generation counters")
    return {"chapter":32,"status":"PASS","report":meta(artifacts/"ch32_report.json"),"config_sha256":CONFIG_SHA,
            "audited_artifacts":report["artifacts"],"source_reference_count":len(cfg["references"]),
            "variants":variants,"budget":budget,"model_forwards_by_audit":0,"test_tokenizations_by_audit":0,
            "scope_limitations":["Independently recreated every packed byte, scale, reconstructed raw FP32 weight and weight-error calculation from source checkpoint via Python scalar math.",
                                 "Independently checked dynamic paths' raw rewards, paired IDs/seeds, actual stored-byte accounting and reported trace work/metric bounds. Numerical logit measurements are not reexecuted by standard-library audit."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=audit(args.artifacts)
    output=args.output or args.artifacts/"ch32_independent_audit.json"
    output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS CH32 independent scalar packed-byte audit",result["budget"]["rollouts"],"rows")
    print("SHA-256",sha(output.read_bytes()))

if __name__=="__main__":
    main()
