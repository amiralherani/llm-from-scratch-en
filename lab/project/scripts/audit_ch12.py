"""An independent RMSNorm audit: scalar Python, analytic derivatives and finite differences."""
from math import fsum, sqrt
from pathlib import Path
import json
import torch
from arabic_llm.rmsnorm import RMSNorm


def oracle(x, w, g, eps):
    y, dx = [], []
    dw = [0.] * len(w)
    d = len(w)
    for row, upstream in zip(x, g):
        r = sqrt(fsum(v*v for v in row)/d + eps)
        vg = [a*b for a,b in zip(upstream,w)]
        dot = fsum(v*a for v,a in zip(vg,row))
        y.append([a*b/r for a,b in zip(row,w)])
        dx.append([v/r - a*dot/(d*r**3) for a,v in zip(row,vg)])
        for i in range(d):
            dw[i] += upstream[i]*row[i]/r
    return y, dx, dw


def main():
    eps = 1e-5
    # a zero row, a constant row, a sign-flipped row, and a mixed, uncentered row.
    x0=[[0.,0.,0.,0.],[2.,2.,2.,2.],[-1.,-2.,-3.,-4.],[1.,-3.,0.5,7.]]
    w0=[1.3,-0.5,0.7,2.]
    g0=[[.5,-1.,.2,3.],[-.8,1.2,.7,1.],[-.2,-.6,.8,1.4],[1.,-.1,2.,-.4]]
    x=torch.tensor(x0,dtype=torch.float64,requires_grad=True)
    weight=torch.tensor(w0,dtype=torch.float64)
    g=torch.tensor(g0,dtype=torch.float64)
    mod=RMSNorm(4,eps=eps,dtype=torch.float64)
    with torch.no_grad():
        mod.weight.copy_(weight)
    y=mod(x)
    (y*g).sum().backward()
    sy,sdx,sdw=oracle(x0,w0,g0,eps)
    def err(a,b):
        return (a.detach()-torch.tensor(b,dtype=torch.float64)).abs().max().item()
    parity={"forward_max_abs":err(y,sy),"dx_max_abs":err(x.grad,sdx),
            "dgamma_max_abs":err(mod.weight.grad,sdw)}
    assert max(parity.values())<1e-10,parity
    # central differences on every element; a smaller step because the zero row has large derivatives.
    h=1e-7
    def objective():
        values,_,_=oracle(x0,w0,g0,eps)
        return fsum(v*u for row,gs in zip(values,g0) for v,u in zip(row,gs))
    checks=[]
    for i in range(len(x0)):
        for j in range(len(w0)):
            old=x0[i][j]
            x0[i][j]=old+h; plus=objective()
            x0[i][j]=old-h; minus=objective()
            x0[i][j]=old
            numerical=(plus-minus)/(2*h)
            analytic=float(x.grad[i,j])
            checks.append({"variable":"x","index":[i,j],"finite_difference":numerical,
                           "autograd":analytic,"abs_error":abs(numerical-analytic)})
    for j in range(len(w0)):
        old=w0[j]
        w0[j]=old+h; plus=objective()
        w0[j]=old-h; minus=objective()
        w0[j]=old
        numerical=(plus-minus)/(2*h)
        analytic=float(mod.weight.grad[j])
        checks.append({"variable":"gamma","index":[j],"finite_difference":numerical,
                       "autograd":analytic,"abs_error":abs(numerical-analytic)})
    for row in checks:
        assert row["abs_error"]<1e-6+1e-7*abs(row["autograd"]),row
    report={"status":"PASS","dtype":"float64","eps":eps,"shape":[4,4],
            "scalar_analytic":parity,"finite_difference_step":h,
            "finite_difference_elements":len(checks),
            "finite_difference_max_abs":max(r["abs_error"] for r in checks),
            "checks":checks}
    path=Path(__file__).resolve().parents[1]/"artifacts/ch12_scalar_audit.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))


if __name__=="__main__":
    main()
