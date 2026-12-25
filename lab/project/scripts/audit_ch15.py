"""Independent scalar audit of SwiGLU forward and backward."""
import math
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]

def sigmoid(x):
    e=math.exp(-abs(x))
    return 1/(1+e) if x>=0 else e/(1+e)

def silu_scalar(x):
    return x*sigmoid(x)

def dsilu(x):
    s=sigmoid(x)
    return s+x*s*(1-s)

def zeros_like(x):
    if isinstance(x,list):
        return [zeros_like(y) for y in x]
    return 0.0

def reference(p,mask,g):
    x,wu,wg,wd,bu,bg,bd=[p[k] for k in
                         ("x","up_weight","gate_weight","down_weight","up_bias","gate_bias","down_bias")]
    d,h=len(x[0]),len(wu)
    grad={k:zeros_like(v) for k,v in p.items()}
    out=[[0.0]*d for _ in x]
    for t,xt in enumerate(x):
        if not mask[t]:
            continue
        u=[math.fsum(w*z for w,z in zip(row,xt))+b for row,b in zip(wu,bu)]
        a=[math.fsum(w*z for w,z in zip(row,xt))+b for row,b in zip(wg,bg)]
        gate=[silu_scalar(z) for z in a]
        v=[u[i]*gate[i] for i in range(h)]
        out[t]=[math.fsum(w*z for w,z in zip(row,v))+b for row,b in zip(wd,bd)]
        gv=[math.fsum(g[t][j]*wd[j][i] for j in range(d)) for i in range(h)]
        gu=[gv[i]*gate[i] for i in range(h)]
        ga=[gv[i]*u[i]*dsilu(a[i]) for i in range(h)]
        for j in range(d):
            grad["down_bias"][j]+=g[t][j]
            for i in range(h):
                grad["down_weight"][j][i]+=g[t][j]*v[i]
            grad["x"][t][j]=math.fsum(gu[i]*wu[i][j]+ga[i]*wg[i][j] for i in range(h))
        for i in range(h):
            grad["up_bias"][i]+=gu[i]
            grad["gate_bias"][i]+=ga[i]
            for j in range(d):
                grad["up_weight"][i][j]+=gu[i]*xt[j]
                grad["gate_weight"][i][j]+=ga[i]*xt[j]
    return out,grad

def array(rows,cols,phase):
    return [[math.sin(phase+.61*i+.27*j) for j in range(cols)] for i in range(rows)]

def main():
    from arabic_llm.swiglu import SwiGLUFeedForward,silu
    d,h,t=3,4,3
    mask=[True,False,True]
    p=dict(x=array(t,d,.4),up_weight=array(h,d,.7),gate_weight=array(h,d,1.5),
           down_weight=array(d,h,2.4),up_bias=[.1,-.2,.3,-.4],
           gate_bias=[-.2,.3,-.1,.4],down_bias=[.2,-.3,.4])
    g=array(t,d,3.2)
    unit=SwiGLUFeedForward(d,h,bias=True,dtype=torch.float64)
    with torch.no_grad():
        for n,w in unit.named_parameters():
            w.copy_(torch.tensor(p[n],dtype=torch.float64))
    x=torch.tensor([p["x"]],dtype=torch.float64,requires_grad=True)
    y=unit(x,valid_mask=torch.tensor([mask],dtype=torch.bool))
    (y*torch.tensor([g],dtype=torch.float64)).sum().backward()
    ref,deriv=reference(p,mask,g)
    actual={"x":x.grad[0],**{n:w.grad for n,w in unit.named_parameters()}}
    err={n:(actual[n]-torch.tensor(z,dtype=torch.float64)).abs().max().item() for n,z in deriv.items()}
    out_err=(y.detach()[0]-torch.tensor(ref,dtype=torch.float64)).abs().max().item()
    assert max(out_err,*err.values())<1e-12
    def loss():
        o,_=reference(p,mask,g)
        return math.fsum(a*b for r,s in zip(o,g) for a,b in zip(r,s))
    fd=[]
    step=1e-6
    for name,z in p.items():
        idxs=[(i,j) for i,row in enumerate(z) for j in range(len(row))] if isinstance(z[0],list) else [(i,) for i in range(len(z))]
        for idx in idxs:
            row=z[idx[0]] if len(idx)==2 else z
            j=idx[-1]
            old=row[j]
            row[j]=old+step; plus=loss()
            row[j]=old-step; minus=loss()
            row[j]=old
            num=(plus-minus)/(2*step)
            ad=float(actual[name][idx])
            fd.append(dict(tensor=name,index=list(idx),finite_difference=num,autograd=ad,abs_error=abs(num-ad)))
    ef=max(r["abs_error"] for r in fd)
    assert ef<1e-7
    assert torch.count_nonzero(y[0,1])==0 and torch.count_nonzero(x.grad[0,1])==0
    vals=[-100.,-20.,-5.,-1.,0.,1.,5.,20.,100.]
    s=torch.tensor(vals,dtype=torch.float64,requires_grad=True)
    ys=silu(s); ys.sum().backward()
    es=(ys.detach()-torch.tensor([silu_scalar(a) for a in vals],dtype=torch.float64)).abs().max().item()
    eg=(s.grad-torch.tensor([dsilu(a) for a in vals],dtype=torch.float64)).abs().max().item()
    assert max(es,eg)<1e-12
    report=dict(status="PASS",dtype="float64",shape=list(x.shape),hidden_dim=h,valid=mask,
                max_output_abs_error=out_err,max_gradient_abs_errors=err,
                silu_output_abs_error=es,silu_gradient_abs_error=eg,
                finite_difference_step=step,finite_difference_elements=len(fd),
                max_finite_difference_abs_error=ef,checks=fd)
    path=ROOT/"artifacts/ch15_scalar_audit.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))

if __name__=="__main__":
    main()
