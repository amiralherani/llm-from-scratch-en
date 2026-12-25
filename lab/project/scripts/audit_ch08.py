"""An independent scalar reference for the projections and causal multi-head attention."""
from math import exp, fsum, sqrt
import torch
from arabic_llm.causal_attention import CausalMultiHeadAttention


def scalar_mha(x, wq, wk, wv, wo, heads, valid):
    # no Torch operations in the reference.
    t, d = len(x), len(x[0])
    dh = d // heads
    def project(w):
        return [[fsum(a*b for a,b in zip(row,col)) for col in w] for row in x]
    q, k, v = [project(w) for w in (wq,wk,wv)]
    att = [[[0.0]*t for _ in range(t)] for _ in range(heads)]
    joined = [[0.0]*d for _ in range(t)]
    for i in range(t):
        if not valid[i]:
            continue
        js = [j for j in range(i+1) if valid[j]]
        for h in range(heads):
            rs = range(h*dh,(h+1)*dh)
            scores = [fsum(q[i][r]*k[j][r] for r in rs)/sqrt(dh) for j in js]
            numer = [exp(s-max(scores)) for s in scores]
            denominator = fsum(numer)
            for j,n in zip(js,numer):
                att[h][i][j] = n/denominator
            for r in rs:
                joined[i][r] = fsum(att[h][i][j]*v[j][r] for j in js)
    out = [[fsum(a*b for a,b in zip(row,col)) for col in wo] for row in joined]
    return out, att


def main():
    torch.set_num_threads(1)
    mha = CausalMultiHeadAttention(4,2,seed=23,dtype=torch.float64)
    raw_x = [[0.2,-1.3,0.8,0.9],[2.0,-0.2,1.6,-0.5],
             [-0.7,0.1,1.0,0.4],[0.6,0.4,-0.2,1.5]]
    valid = [True,False,True,True]
    upstream = [[0.3,0.2,-0.7,1.0],[0.8,0.5,0.4,0.0],
                [-0.6,0.3,0.5,0.7],[0.4,-0.9,0.1,0.6]]
    matrices = [mha.qkv.q_weight,mha.qkv.k_weight,mha.qkv.v_weight,mha.out_weight]
    raw_matrices = [p.detach().tolist() for p in matrices]
    x = torch.tensor([raw_x],dtype=torch.float64,requires_grad=True)
    mask = torch.tensor([valid])
    o,a = mha(x,valid_mask=mask)
    ro,ra = scalar_mha(raw_x,*raw_matrices,2,valid)
    for name,actual,expected in (("output",o,ro),("weights",a,ra)):
        reference = torch.tensor([expected],dtype=torch.float64)
        print(f"{name:10s} max_abs_error={(actual-reference).abs().max().item():.16e}")
        torch.testing.assert_close(actual,reference,atol=1e-12,rtol=1e-12)
    (o*torch.tensor([upstream],dtype=torch.float64)).sum().backward()

    def loss():
        r = scalar_mha(raw_x,*raw_matrices,2,valid)[0]
        return fsum(a*b for row,u in zip(r,upstream) for a,b in zip(row,u))

    # central differences for every element of the input and the four parameters.
    h = 1e-5
    errors = []
    for name,var,grad in zip(("x","Wq","Wk","Wv","Wo"),
                             [raw_x,*raw_matrices],
                             [x.grad[0],*[p.grad for p in matrices]]):
        errs = []
        for i,row in enumerate(var):
            for j,original in enumerate(row):
                row[j] = original+h
                hi = loss()
                row[j] = original-h
                lo = loss()
                row[j] = original
                errs.append(abs((hi-lo)/(2*h)-grad[i,j].item()))
        errors.extend(errs)
        print(f"finite_difference_{name:2s} max_abs_error={max(errs):.16e}")
    print(f"finite_difference_all_{len(errors)}_entries max_abs_error={max(errors):.16e}")
    assert len(errors)==80 and max(errors)<1e-8
    assert x.grad[0,1].count_nonzero()==0

    # the past does not change when the future is edited, and the gradient flowing back to the future is zero.
    with torch.no_grad():
        changed=x.detach().clone()
        changed[:,2:]*=17
        new_o,new_a=mha(changed,valid_mask=mask)
        torch.testing.assert_close(new_o[:,:2],o[:,:2],atol=0,rtol=0)
        torch.testing.assert_close(new_a[:,:,:2],a[:,:,:2],atol=0,rtol=0)
    x2=x.detach().clone().requires_grad_(True)
    early,_=mha(x2,valid_mask=mask)
    future_grad=torch.autograd.grad(early[:,0].sum(),x2)[0][:,1:]
    assert future_grad.count_nonzero()==0
    print("future_gradient_nonzero_count=0")
    print("CH08_INDEPENDENT_SCALAR_AND_FINITE_DIFFERENCES_PASS")


if __name__=="__main__":
    main()
