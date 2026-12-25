"""An independent scalar reference for the RoPE rotation and its derivative."""
import math
from pathlib import Path
import json
import torch
from arabic_llm.rope import RotaryEmbedding

def rotate(rows, offset, base, inverse=False):
    out=[]
    for t,row in enumerate(rows):
        d=len(row)
        dst=[]
        for j in range(0,d,2):
            angle=(offset+t)*base**(-j/d)*(-1 if inverse else 1)
            c,s=math.cos(angle),math.sin(angle)
            a,b=row[j:j+2]
            dst.extend([a*c-b*s,a*s+b*c])
        out.append(dst)
    return out

def main():
    a=[[1.,-2.,3.,4.,-.2,.3],[-.8,2.,0.,-1.,4.,.7],[3.,-1.,2.,9.,-.6,.4]]
    g0=[[.3,.7,-.4,.2,.8,-.5],[.9,.1,.6,-.3,1.,.4],[-.7,1.,.2,1.4,-.2,.6]]
    offset,base=5,10000.
    rope=RotaryEmbedding(6,128,base=base)
    x=torch.tensor(a,dtype=torch.float64).reshape(1,1,3,6).requires_grad_()
    g=torch.tensor(g0,dtype=torch.float64).reshape_as(x)
    y=rope(x,offset=offset)
    (y*g).sum().backward()
    ref=rotate(a,offset,base)
    adj=rotate(g0,offset,base,True)
    ey=(y.detach().reshape(3,6)-torch.tensor(ref,dtype=torch.float64)).abs().max().item()
    eg=(x.grad.reshape(3,6)-torch.tensor(adj,dtype=torch.float64)).abs().max().item()
    en=(y.detach().square().sum(-1)-x.detach().square().sum(-1)).abs().max().item()
    assert ey<1e-12 and eg<1e-12 and en<1e-11
    def loss():
        return math.fsum(v*u for row,gr in zip(rotate(a,offset,base),g0) for v,u in zip(row,gr))
    checks=[]
    h=1e-6
    for t,row in enumerate(a):
        for j,old in enumerate(row):
            row[j]=old+h; plus=loss()
            row[j]=old-h; minus=loss()
            row[j]=old
            num=(plus-minus)/(2*h); ad=float(x.grad[0,0,t,j])
            checks.append(dict(index=[t,j],finite_difference=num,autograd=ad,abs_error=abs(num-ad)))
    ef=max(r["abs_error"] for r in checks)
    assert ef<1e-7
    # check the sign in the relation q^T R(n-m) k and shifting both positions together.
    q=torch.tensor([1.,-2.,3.,4.,-5.,.5],dtype=torch.float64).reshape(1,1,1,6)
    k=torch.tensor([.5,2.,-.3,1.,2.,5.],dtype=torch.float64).reshape_as(q)
    m,n=17,4
    dot=float((rope(q,offset=m)*rope(k,offset=n)).sum())
    rot=rotate([k.flatten().tolist()],n-m,base)[0]
    relative=math.fsum(v*u for v,u in zip(q.flatten().tolist(),rot))
    er=abs(dot-relative)
    shifted=float((rope(q,offset=m+23)*rope(k,offset=n+23)).sum())
    es=abs(shifted-dot)
    assert er<1e-12 and es<1e-12
    report=dict(status="PASS",dtype="float64",shape=[1,1,3,6],base=base,offset=offset,
                max_forward_abs_error=ey,max_adjoint_gradient_abs_error=eg,
                squared_norm_max_abs_error=en,relative_dot_abs_error=er,
                common_shift_dot_abs_error=es,finite_difference_step=h,
                finite_difference_elements=len(checks),max_finite_difference_abs_error=ef,checks=checks)
    path=Path(__file__).resolve().parents[1]/"artifacts/ch13_scalar_audit.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))

if __name__=="__main__":
    main()
