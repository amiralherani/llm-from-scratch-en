"""An independent scalar audit: GQA and summing the K/V gradients."""
import json
import math
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]

def zeros(h,t,d):
    return [[[0.0 for _ in range(d)] for _ in range(t)] for _ in range(h)]

def reference(q,k,v,valid,go,ga):
    h,t,d=len(q),len(q[0]),len(q[0][0])
    kv,dv=len(k),len(v[0][0])
    group=h//kv
    scale=1/math.sqrt(d)
    o,a=zeros(h,t,dv),zeros(h,t,t)
    dq,dk,dvv=zeros(h,t,d),zeros(kv,t,d),zeros(kv,t,dv)
    for i in range(h):
        m=i//group
        for p in range(t):
            js=[j for j in range(p+1) if valid[p] and valid[j]]
            if not js:
                continue
            logits=[math.fsum(q[i][p][z]*k[m][j][z] for z in range(d))*scale for j in js]
            mx=max(logits)
            ex=[math.exp(x-mx) for x in logits]
            den=math.fsum(ex)
            w=[e/den for e in ex]
            for j,wj in zip(js,w):
                a[i][p][j]=wj
            o[i][p]=[math.fsum(wj*v[m][j][z] for j,wj in zip(js,w)) for z in range(dv)]
            # summing each head's contributions into the shared K/V.
            dw=[ga[i][p][j]+math.fsum(go[i][p][z]*v[m][j][z] for z in range(dv)) for j in js]
            corr=math.fsum(wj*dwij for wj,dwij in zip(w,dw))
            for j,wj,dwij in zip(js,w,dw):
                ds=wj*(dwij-corr)*scale
                for z in range(d):
                    dq[i][p][z]+=ds*k[m][j][z]
                    dk[m][j][z]+=ds*q[i][p][z]
                for z in range(dv):
                    dvv[m][j][z]+=wj*go[i][p][z]
    return o,a,dq,dk,dvv

def values(h,t,d,phase):
    return [[[math.sin(phase+.37*i+.61*j+.29*z) for z in range(d)] for j in range(t)] for i in range(h)]

def main():
    from arabic_llm.gqa_attention import grouped_causal_scaled_dot_product_attention
    h,kv,t,d,dv=4,2,4,2,3
    valid=[True,False,True,True]
    q,k,v=values(h,t,d,.1),values(kv,t,d,1.),values(kv,t,dv,2.)
    go,ga=values(h,t,dv,3.),values(h,t,t,4.)
    make=lambda a: torch.tensor([a],dtype=torch.float64)
    inputs=[make(x).requires_grad_() for x in (q,k,v)]
    mask=torch.tensor([valid],dtype=torch.bool)
    o,a=grouped_causal_scaled_dot_product_attention(*inputs,valid_mask=mask)
    ((o*make(go)).sum()+(a*make(ga)).sum()).backward()
    ref=reference(q,k,v,valid,go,ga)
    got=[o,a]+[x.grad for x in inputs]
    errors=[(x.detach()-make(y)).abs().max().item() for x,y in zip(got,ref)]
    assert max(errors)<1e-12,errors
    def loss():
        oo,aa,*_=reference(q,k,v,valid,go,ga)
        return math.fsum(math.fsum(a*b for a,b in zip(r,s))
            for x,y in ((oo,go),(aa,ga)) for xx,yy in zip(x,y) for r,s in zip(xx,yy))
    fd=[]
    step=1e-6
    for name,values_,tensor in zip(("q","k","v"),(q,k,v),inputs):
        for i,head in enumerate(values_):
            for j,row in enumerate(head):
                for z,old in enumerate(row):
                    row[z]=old+step; plus=loss()
                    row[z]=old-step; minus=loss()
                    row[z]=old
                    num=(plus-minus)/(2*step)
                    ad=float(tensor.grad[0,i,j,z])
                    fd.append(dict(tensor=name,index=[i,j,z],finite_difference=num,autograd=ad,abs_error=abs(num-ad)))
    ef=max(r["abs_error"] for r in fd)
    assert ef<1e-7,ef
    assert torch.count_nonzero(a[0,:,~mask[0],:])==0
    assert torch.count_nonzero(a[0,:,:,~mask[0]])==0
    assert torch.count_nonzero(a.triu(1))==0
    report=dict(status="PASS",dtype="float64",q_shape=list(inputs[0].shape),
        k_shape=list(inputs[1].shape),v_shape=list(inputs[2].shape),valid=valid,
        max_errors=dict(zip(("context","weights","q_gradient","k_gradient","v_gradient"),errors)),
        finite_difference_step=step,finite_difference_elements=len(fd),max_finite_difference_abs_error=ef,checks=fd)
    path=ROOT/"artifacts/ch14_scalar_audit.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))

if __name__=="__main__":
    main()
