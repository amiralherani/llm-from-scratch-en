"""An independent FP64 reference for full inference on the frozen CH38/39 lineage.

It does not import PyTorch, the model or the KV engine. It reads trusted ZIP files pinned
by given fingerprints; it is not a general weight loader, a training path or a production server.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
import math
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_SHA = "fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c"
STAGES = {
    "base": ("artifacts/ch38/terminal.ckpt", "32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02", "02785319faa3a3d2f5d65a3b2912e81f4f97f2caf373db4dae379efe6f13525d"),
    "sft": ("artifacts/ch39/sft.ckpt", "bf39df5858eaae76ac1dc72b5823ad03772d988e58a070ac4f132080dca63a04", "bc468a7200370c0cecd5fcae90da7f47543e76c5cd854967dacb843a7b702da8"),
    "dpo": ("artifacts/ch39/dpo.ckpt", "776e9a9069ebe6a4c2025eed58be698a8460a995f12d31b989c1346523873061", "663c9f10e6cb704f1eb92c758986a96b6b45c8291fd9eba2300edc55868b2bb7"),
}
V, D, L, H, HK, DH, F, CTX = 1024, 128, 4, 4, 2, 32, 384, 256
PAD, BOS, EOS = 256, 257, 258

def check(condition, message):
    if not condition:
        raise ValueError(message)

def digest(raw):
    return sha256(raw).hexdigest()

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")

def shapes():
    out = {"token_embedding.weight": (V,D), "final_norm.weight": (D,)}
    for i in range(L):
        for k,s in {
            "attention.qkv.q_weight": (D,D), "attention.qkv.k_weight": (HK*DH,D),
            "attention.qkv.v_weight": (HK*DH,D), "attention.out_weight": (D,D),
            "norm1.weight": (D,), "norm2.weight": (D,), "ffn.gate_weight": (F,D),
            "ffn.up_weight": (F,D), "ffn.down_weight": (D,F),
        }.items():
            out[f"blocks.{i}.{k}"]=s
    return out

def load_weights(stage, root=ROOT):
    check(type(stage) is str and stage in STAGES, "explicit stage required")
    rel, expected_sha, expected_model = STAGES[stage]
    path=Path(root)/rel
    # we check all the bytes before opening the ZIP, and we do not run pickle.
    raw=path.read_bytes()
    check(digest(raw)==expected_sha, "checkpoint SHA mismatch")
    import io
    result, fingerprints = {}, {}
    expected=shapes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        check(len(names)==len(set(names)) and z.testzip() is None,"ZIP integrity")
        m=json.loads(z.read("manifest.json"))
        check(m["byte_order"]=="little","byte order")
        for e in m["tensors"]:
            if not e["name"].startswith("model/"):
                # Base carries the optimizer/RNG from CH21; we do not load them to compute inference.
                check(stage=="base", "unexpected non-model member")
                continue
            key=e["name"][6:]
            check(key in expected and key not in result and tuple(e["shape"])==expected[key] and
                  e["dtype"]=="float32","weight shape/name/dtype")
            data=z.read(e["member"])
            check(len(data)==e["nbytes"]==math.prod(expected[key])*4 and digest(data)==e["sha256"],"tensor SHA")
            w=np.frombuffer(data,dtype="<f4").reshape(expected[key]).astype(np.float64)
            check(bool(np.isfinite(w).all()),"nonfinite weight")
            w.flags.writeable=False
            result[key]=w
            fingerprints[key]={"shape":list(expected[key]),"dtype":"torch.float32","sha256":digest(data)}
    check(set(result)==set(expected) and sum(w.size for w in result.values())==918656,"weight coverage")
    check(digest(canonical(fingerprints))==expected_model,"model digest mismatch")
    return result

class FrozenBPE:
    """Independent decoding and encoding: we apply the merge rules in the recorded order."""
    def __init__(self, root=ROOT):
        raw=(Path(root)/"artifacts/ch38/tokenizer.json").read_bytes()
        check(digest(raw)==TOKENIZER_SHA,"tokenizer SHA")
        self.merges=json.loads(raw)["merges"]
        self.vocab={i:bytes([i]) for i in range(256)}
        for i,(a,b) in enumerate(self.merges,259):
            self.vocab[i]=self.vocab[a]+self.vocab[b]
        check(len(self.vocab)+3==V,"vocab coverage")

    def encode(self, text):
        check(type(text) is str and len(text)>0,"nonempty string")
        ids=list(text.encode("utf-8",errors="strict"))
        for j,(a,b) in enumerate(self.merges,259):
            new=[]; i=0
            while i<len(ids):
                if i+1<len(ids) and ids[i]==a and ids[i+1]==b:
                    new.append(j); i+=2
                else:
                    new.append(ids[i]); i+=1
            ids=new
        return ids

    def decode(self, ids, errors="strict"):
        return b"".join(self.vocab[i] for i in ids if i not in (PAD,BOS,EOS)).decode("utf-8",errors)

    def prompt(self, messages):
        roles=[m["role"] for m in messages]
        check(roles in (["user"],["system","user"]),"one-turn prompt only")
        ids=[BOS]
        for m in messages:
            ids.extend(self.encode("["+m["role"]+"]\n"))
            ids.extend(self.encode(m["content"]))
            ids.append(EOS)
        ids.extend(self.encode("[assistant]\n"))
        return ids

def rms(x, weight):
    return x / np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)*weight

def rope(x):
    # x [H,T,Dh]; the adjacent pairs (0,1), then (2,3)...
    angles=np.arange(x.shape[1])[:,None]*np.exp(-math.log(10000)*2*np.arange(DH//2)/DH)[None,:]
    c,s=np.cos(angles),np.sin(angles)
    y=np.empty_like(x)
    y[...,0::2]=x[...,0::2]*c-x[...,1::2]*s
    y[...,1::2]=x[...,0::2]*s+x[...,1::2]*c
    return y

def softmax(x):
    e=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def full_logits(weights, ids):
    """B=1, full length without padding; the output is [T,V]. No KV and no packing."""
    check(isinstance(ids,(list,tuple)) and 1<=len(ids)<=CTX and
          all(type(i) is int and 0<=i<V and i!=PAD for i in ids),"token IDs or context")
    t=len(ids)
    x=weights["token_embedding.weight"][list(ids)]
    mask=np.triu(np.ones((t,t),dtype=bool),1)
    for i in range(L):
        w=lambda key: weights[f"blocks.{i}.{key}"]
        z=rms(x,w("norm1.weight"))  # [T,D]
        q=rope((z@w("attention.qkv.q_weight").T).reshape(t,H,DH).transpose(1,0,2))
        k=rope((z@w("attention.qkv.k_weight").T).reshape(t,HK,DH).transpose(1,0,2))
        v=(z@w("attention.qkv.v_weight").T).reshape(t,HK,DH).transpose(1,0,2)
        # a reference repeat only, to secure the GQA map: [0,0,1,1].
        k=np.repeat(k,H//HK,axis=0); v=np.repeat(v,H//HK,axis=0)
        scores=(q@k.transpose(0,2,1))/math.sqrt(DH)  # [H,T,T]
        scores[:,mask]=-np.inf
        a=(softmax(scores)@v).transpose(1,0,2).reshape(t,D)
        x=x+a@w("attention.out_weight").T
        z=rms(x,w("norm2.weight"))
        g=z@w("ffn.gate_weight").T
        # a stable SiLU; no exp(+large).
        sig=np.exp(-np.logaddexp(0,-g))
        x=x+((g*sig)*(z@w("ffn.up_weight").T))@w("ffn.down_weight").T
    logits=rms(x,weights["final_norm.weight"])@weights["token_embedding.weight"].T
    check(logits.shape==(t,V) and bool(np.isfinite(logits).all()),"logit shape/numerics")
    return logits

def greedy(weights, prefix, budget):
    check(type(budget) is int and budget>=1 and len(prefix)+budget<=CTX,"generation context")
    ids=list(prefix); out=[]; minimum=math.inf
    for _ in range(budget):
        scores=full_logits(weights,ids)[-1].copy()
        scores[[PAD,BOS]]=-np.inf
        i=int(np.argmax(scores))
        top=np.partition(scores,-2)[-2:]
        minimum=min(minimum,float(top.max()-top.min()))
        out.append(i); ids.append(i)
        if i==EOS:
            break
    return out,minimum

def assistant_nll(weights,prefix,answer):
    check(len(answer)>0 and len(prefix)+len(answer)<=CTX,"answer context")
    logits=full_logits(weights,list(prefix)+list(answer[:-1]))[len(prefix)-1:]
    targets=np.asarray(answer,dtype=int)
    m=logits.max(axis=-1)
    costs=m+np.log(np.exp(logits-m[:,None]).sum(axis=-1))-logits[np.arange(len(targets)),targets]
    return math.fsum(costs.tolist())
