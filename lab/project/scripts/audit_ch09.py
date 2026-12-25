"""An independent reference for the FFN: scalar loops, analytic derivatives and finite differences."""
from math import erfc, exp, fsum, pi, sqrt, tanh
import torch
from arabic_llm.feedforward import FeedForward

def scalar_activation(x, mode):
    if mode == "none":
        cdf = 0.5*erfc(-x/sqrt(2))
        return x*cdf, cdf+x*exp(-x*x/2)/sqrt(2*pi)
    u = sqrt(2/pi)*(x+0.044715*x**3)
    t = tanh(u)
    return 0.5*x*(1+t), 0.5*(1+t)+0.5*x*(1-t*t)*sqrt(2/pi)*(1+3*0.044715*x*x)

def scalar_oracle(x, wu, wd, bu, bd, valid, upstream, mode):
    """Computes the values and their derivatives without any Torch operation."""
    d,f,t=len(wd),len(wu),len(x)
    y=[[0.0]*d for _ in range(t)]
    dx=[[0.0]*d for _ in range(t)]
    dwu=[[0.0]*d for _ in range(f)]
    dwd=[[0.0]*f for _ in range(d)]
    dbu=[0.0]*f
    dbd=[0.0]*d
    for i in range(t):
        if not valid[i]:
            continue
        z=[fsum(x[i][j]*wu[k][j] for j in range(d))+bu[k] for k in range(f)]
        hv,dg=zip(*(scalar_activation(v,mode) for v in z))
        y[i]=[fsum(hv[k]*wd[j][k] for k in range(f))+bd[j] for j in range(d)]
        dy=upstream[i]
        dz=[fsum(dy[j]*wd[j][k] for j in range(d))*dg[k] for k in range(f)]
        for j in range(d):
            dbd[j]+=dy[j]
            dx[i][j]=fsum(dz[k]*wu[k][j] for k in range(f))
            for k in range(f):
                dwd[j][k]+=dy[j]*hv[k]
        for k in range(f):
            dbu[k]+=dz[k]
            for j in range(d):
                dwu[k][j]+=dz[k]*x[i][j]
    return y,(dx,dwu,dwd,dbu,dbd)

def flatten_slots(values):
    if isinstance(values[0],list):
        return [(row,j) for row in values for j in range(len(row))]
    return [(values,j) for j in range(len(values))]

def main():
    torch.set_num_threads(1)
    for mode in ("none","tanh"):
        ff=FeedForward(3,4,bias=True,approximate=mode,seed=23,dtype=torch.float64)
        with torch.no_grad():
            ff.up_bias.copy_(torch.tensor([0.1,-0.2,0.3,0.4],dtype=torch.float64))
            ff.down_bias.copy_(torch.tensor([0.4,-0.3,0.2],dtype=torch.float64))
        raw_x=[[0.2,-1.3,0.8],[2.0,-0.2,1.6],[-0.7,0.1,1.0]]
        valid=[True,False,True]
        upstream=[[0.3,0.2,-0.7],[0.8,0.5,0.4],[-0.6,0.3,0.5]]
        params=[ff.up_weight,ff.down_weight,ff.up_bias,ff.down_bias]
        raw=[p.detach().tolist() for p in params]
        x=torch.tensor([raw_x],dtype=torch.float64,requires_grad=True)
        mask=torch.tensor([valid])
        y=ff(x,valid_mask=mask)
        ry,rg=scalar_oracle(raw_x,*raw,valid,upstream,mode)
        torch.testing.assert_close(y,torch.tensor([ry],dtype=torch.float64),atol=1e-12,rtol=1e-12)
        print(f"{mode} output max_abs_error={(y-torch.tensor([ry],dtype=y.dtype)).abs().max().item():.16e}")
        (y*torch.tensor([upstream],dtype=y.dtype)).sum().backward()
        grads=[x.grad[0],*[p.grad for p in params]]
        def loss():
            yy=scalar_oracle(raw_x,*raw,valid,upstream,mode)[0]
            return fsum(a*b for row,u in zip(yy,upstream) for a,b in zip(row,u))
        all_errs=[]
        for name,var,grad,ref in zip(("x","Wu","Wd","bu","bd"),[raw_x,*raw],grads,rg):
            ref_tensor=torch.tensor(ref,dtype=torch.float64)
            torch.testing.assert_close(grad,ref_tensor,atol=1e-12,rtol=1e-12)
            print(f"{mode} analytic_{name} max_abs_error={(grad-ref_tensor).abs().max().item():.16e}")
            h=1e-5
            for (row,j),g in zip(flatten_slots(var),grad.flatten().tolist()):
                original=row[j]
                row[j]=original+h; hi=loss()
                row[j]=original-h; lo=loss()
                row[j]=original
                all_errs.append(abs((hi-lo)/(2*h)-g))
        assert len(all_errs)==40 and max(all_errs)<1e-8
        assert x.grad[0,1].count_nonzero()==0
        print(f"{mode} finite_difference_all_{len(all_errs)}_entries max_abs_error={max(all_errs):.16e}")
        with torch.no_grad():
            changed=x.detach().clone()
            changed[:,2]*=17
            yy=ff(changed,valid_mask=mask)
            torch.testing.assert_close(yy[:,:2],y[:,:2],atol=0,rtol=0)
        x2=x.detach().clone().requires_grad_(True)
        local=torch.autograd.grad(ff(x2,valid_mask=mask)[:,0].sum(),x2)[0]
        assert local[:,1:].count_nonzero()==0
    print("CH09_INDEPENDENT_SCALAR_ANALYTIC_FINITE_DIFFERENCES_PASS")

if __name__=="__main__":
    main()
