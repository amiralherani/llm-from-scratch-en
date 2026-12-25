"""Independent scalar audit: shared embedding/output gradient decomposition."""
import json
import math
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]

def scalar_reference(w,ids,targets,valid):
    v,d=len(w),len(w[0])
    enc=[[0.0]*d for _ in w]
    dec=[[0.0]*d for _ in w]
    loss=0.0
    n=sum(valid)
    for i,t,m in zip(ids,targets,valid):
        if not m:
            continue
        h=w[i]
        logits=[math.fsum(x*y for x,y in zip(h,row)) for row in w]
        mx=max(logits)
        exp=[math.exp(z-mx) for z in logits]
        den=math.fsum(exp)
        loss+=(mx+math.log(den)-logits[t])/n
        g=[(x/den-(j==t))/n for j,x in enumerate(exp)]
        for k in range(d):
            enc[i][k]+=math.fsum(g[j]*w[j][k] for j in range(v))
            for j in range(v):
                dec[j][k]+=g[j]*h[k]
    grad=[[a+b for a,b in zip(row1,row2)] for row1,row2 in zip(enc,dec)]
    return loss,enc,dec,grad

def main():
    values=[[.15,-.25,.35],[.2,.3,-.4],[-.3,.6,.1],[.9,-.5,.2],[.1,.3,-.2]]
    ids=[1,2,1,0]
    targets=[2,1,3,0]
    valid=[True,True,True,False]
    ti,tt=torch.tensor(ids),torch.tensor(targets)
    mask=torch.tensor(valid,dtype=torch.bool)
    w=torch.tensor(values,dtype=torch.float64,requires_grad=True)
    h=w[ti].masked_fill(~mask[:,None],0.)
    logits=h@w.T
    loss=torch.nn.functional.cross_entropy(logits[mask],tt[mask])
    loss.backward()
    inp=w.detach().clone().requires_grad_()
    out=w.detach().clone().requires_grad_()
    split_logits=inp[ti].masked_fill(~mask[:,None],0.)@out.T
    split_loss=torch.nn.functional.cross_entropy(split_logits[mask],tt[mask])
    split_loss.backward()
    ref_loss,enc,dec,grad=scalar_reference(values,ids,targets,valid)
    err={
        "loss":abs(loss.item()-ref_loss),
        "input_gradient":(inp.grad-torch.tensor(enc,dtype=w.dtype)).abs().max().item(),
        "output_gradient":(out.grad-torch.tensor(dec,dtype=w.dtype)).abs().max().item(),
        "shared_gradient":(w.grad-torch.tensor(grad,dtype=w.dtype)).abs().max().item(),
        "autograd_sum":(w.grad-(inp.grad+out.grad)).abs().max().item(),
    }
    assert max(err.values())<1e-12
    assert inp.grad[0].count_nonzero()==0
    assert w.grad[0].abs().sum().item()>0
    fd=[]
    step=1e-6
    for j,row in enumerate(values):
        for k,old in enumerate(row):
            row[k]=old+step; plus=scalar_reference(values,ids,targets,valid)[0]
            row[k]=old-step; minus=scalar_reference(values,ids,targets,valid)[0]
            row[k]=old
            num=(plus-minus)/(2*step)
            ad=float(w.grad[j,k])
            fd.append(dict(index=[j,k],finite_difference=num,autograd=ad,abs_error=abs(num-ad)))
    ef=max(r["abs_error"] for r in fd)
    assert ef<1e-8
    # AdamW state for a single registered parameter: exactly one moment pair.
    opt=torch.optim.AdamW([w],lr=.001,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    before=w.detach().clone()
    expected=before*(1-.001*.01)-.001*w.grad/(w.grad.abs()+1e-8)
    opt.step()
    update_error=(w.detach()-expected).abs().max().item()
    assert update_error<1e-12 and len(opt.state)==1
    assert opt.state[w]["exp_avg"].shape==w.shape
    report=dict(status="PASS",dtype="float64",toy_vocab_size=5,hidden_dim=3,
                input_ids=ids,targets=targets,valid=valid,
                max_errors=err,finite_difference_step=step,finite_difference_elements=len(fd),
                max_finite_difference_abs_error=ef,pad_input_grad=inp.grad[0].tolist(),
                pad_shared_grad=w.grad[0].tolist(),adamw_first_step_max_abs_error=update_error,
                adamw_state_entries=len(opt.state),checks=fd,
                note="Toy identity network, no transformer layers; full architecture verification separate.")
    path=ROOT/"artifacts/ch16_scalar_audit.json"
    path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},indent=2))

if __name__=="__main__":
    main()
