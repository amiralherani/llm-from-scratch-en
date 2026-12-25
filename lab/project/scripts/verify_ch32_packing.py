"""CH32 scalar independent oracle: raw GRPO bytes -> every packed code and scale.
No torch or quantizer imports. Only trusted frozen archive paths.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5"
MODEL_SHA = "a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5"
G = 32


def need(condition, message):
    if not condition:
        raise ValueError(message)


def h(data):
    return sha256(data).hexdigest()


def f32(value):
    return struct.unpack("<f", struct.pack("<f",value))[0]


def scale_of(values, qmax):
    maxabs = max(abs(x) for x in values)
    if maxabs == 0:
        return 1.0
    s = max(f32(maxabs/qmax), 2.0**-149)
    if s*qmax < maxabs:
        bits = struct.unpack("<I",struct.pack("<f",s))[0]
        s = struct.unpack("<f",struct.pack("<I",bits+1))[0]
    return s


def raw_tensors(path):
    with ZipFile(path) as z:
        need(z.testzip() is None, "CRC")
        manifest=json.loads(z.read("manifest.json"))
        meta_raw=z.read("metadata.json")
        need(h(meta_raw)==manifest["metadata"]["sha256"], "metadata hash")
        meta=json.loads(meta_raw)
        tensors={}
        for spec in manifest["tensors"]:
            name=spec["name"]
            raw=z.read(spec["member"])
            need(name not in tensors and len(raw)==spec["nbytes"]
                 and h(raw)==spec["sha256"], "tensor bytes")
            tensors[name]=(spec["shape"],spec["dtype"],raw)
        return meta,tensors


def scalar_pack(shape, raw, bits):
    r,c = shape
    values=struct.unpack(f"<{r*c}f",raw)
    groups=(c+G-1)//G
    qmax=2**(bits-1)-1
    codes=bytearray()
    scales=bytearray()
    reconstructed=bytearray()
    maxerr=ss=0.0
    for row in range(r):
        for group in range(groups):
            first=row*c+group*G
            n=min(G,c-group*G)
            weights=values[first:first+n]+(0.0,)*(G-n)
            s=scale_of(weights,qmax)
            scales.extend(struct.pack("<f",s))
            q=[max(-qmax,min(qmax,round(w/s))) for w in weights]
            code=[x+qmax for x in q]
            if bits==4:
                codes.extend(code[i]|(code[i+1]<<4) for i in range(0,G,2))
            else:
                codes.extend(code)
            for old,quant in zip(weights[:n],q[:n]):
                after=f32(max(-3.4028234663852886e38,min(3.4028234663852886e38,s*quant)))
                reconstructed.extend(struct.pack("<f",after))
                error=after-old
                maxerr=max(maxerr,abs(error))
                ss+=error*error
    return bytes(codes),bytes(scales),bytes(reconstructed),maxerr,ss


def model_digest(reconstructed):
    specs={name:{"shape":shape,"dtype":"torch.float32","sha256":h(raw)}
           for name,(shape,raw) in reconstructed.items()}
    return h(json.dumps(specs,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())


def verify(artifacts):
    src=ROOT/"artifacts/ch28_grpo.ckpt"
    need(h(src.read_bytes())==SOURCE_SHA,"source checkpoint")
    sm,st=raw_tensors(src)
    need(sm["model_sha256"]==MODEL_SHA,"source model")
    source={name.removeprefix("model/"):(shape,raw) for name,(shape,dtype,raw) in st.items()
            if name.startswith("model/") and dtype=="float32"}
    need(len(source)==len(st) and model_digest(source)==MODEL_SHA,"source raw digest")
    results=[]
    for bits in (8,4):
        path=artifacts/f"ch32_int{bits}.ckpt"
        qm,qt=raw_tensors(path)
        need(qm["bits"]==bits and qm["group_size"]==G and qm["source_model_sha256"]==MODEL_SHA
             and qm["source_checkpoint_sha256"]==SOURCE_SHA,"quant lineage")
        expected_names=set()
        reconstructed={}
        maxerr=ss=0.0
        n=groups_total=cb=sb=pb=0
        for name,(shape,raw) in source.items():
            n+=math.prod(shape)
            if len(shape)==1:
                key="fp32/"+name; expected_names.add(key)
                need(qt[key]==(shape,"float32",raw),"passthrough "+name)
                reconstructed[name]=(shape,raw)
                pb+=len(raw)
                continue
            r,c=shape; groups=(c+G-1)//G
            groups_total+=r*groups
            codes,scales,recon,mx,se=scalar_pack(shape,raw,bits)
            ck,sk="codes/"+name,"scales/"+name
            expected_names.update((ck,sk))
            need(qt[ck]==([r,groups,G if bits==8 else G//2],"uint8",codes),"code "+name)
            need(qt[sk]==([r,groups],"float32",scales),"scale "+name)
            reconstructed[name]=(shape,recon)
            cb+=len(codes); sb+=len(scales); maxerr=max(maxerr,mx); ss+=se
        need(expected_names==set(qt),"unexpected tensor names")
        digest=model_digest(reconstructed)
        need(digest==qm["reconstructed_model_sha256"],"independent reconstructed model digest")
        stats=qm["stats"]
        need((cb,sb,pb,cb+sb+pb)==tuple(stats[k] for k in ("code_bytes","scale_bytes","passthrough_bytes","payload_bytes")),"payload budget")
        results.append({"bits":bits,"status":"PASS","source_parameters":n,"groups":groups_total,
                        "codes_bytes_verified":cb,"scale_bytes_verified":sb,"passthrough_bytes_verified":pb,
                        "reconstructed_model_sha256":digest,"max_abs_weight_error":maxerr,
                        "weight_rmse_all_parameters":math.sqrt(ss/n),"file_sha256":h(path.read_bytes())})
    return {"chapter":32,"status":"PASS","method":"stdlib struct and scalar nearest-even, independent of PyTorch implementation",
            "source_sha256":SOURCE_SHA,"source_model_sha256":MODEL_SHA,"variants":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=verify(args.artifacts)
    args.output.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("PASS all stored codes & scales and reconstructed model digests")
