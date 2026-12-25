"""An independent audit of the transformer: Python loops, scalar math and central finite differences."""
from math import erfc, exp, fsum, sqrt
import json
from pathlib import Path
import torch
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM


def linear(row, weight, bias=None):
    return [fsum(x * w for x, w in zip(row, wr)) + (0 if bias is None else bias[j])
            for j, wr in enumerate(weight)]


def ln(row, scale, bias, eps):
    mean = fsum(row) / len(row)
    var = fsum((x - mean)**2 for x in row) / len(row)
    return [(x - mean) / sqrt(var + eps) * w + b
            for x, w, b in zip(row, scale, bias)]


def reference(ids, w, cfg, eps):
    """Calls no torch operation; applies the equations to Python lists."""
    d = cfg.embedding_dim
    dh = d // cfg.num_heads
    result = []
    for seq in ids:
        keep = [i != cfg.pad_id for i in seq]
        z = [[w['token_embedding.weight'][token][k] + w['position_weight'][t][k]
              for k in range(d)] if keep[t] else [0.0]*d for t, token in enumerate(seq)]
        for l in range(cfg.num_layers):
            p = f'blocks.{l}.'
            n = [ln(r, w[p+'norm1.weight'], w[p+'norm1.bias'], eps[l][0]) for r in z]
            q, k, v = ([linear(r, w[p+'attention.qkv.'+name+'_weight']) for r in n]
                       for name in ('q', 'k', 'v'))
            a = []
            for t, yes in enumerate(keep):
                if not yes:
                    a.append([0.0]*d)
                    continue
                keys = [s for s in range(t+1) if keep[s]]
                merged = []
                for h in range(cfg.num_heads):
                    ix = range(h*dh, (h+1)*dh)
                    scores = [fsum(q[t][j]*k[s][j] for j in ix)/sqrt(dh) for s in keys]
                    exps = [exp(x-max(scores)) for x in scores]
                    den = fsum(exps)
                    merged.extend(fsum(e*v[s][j] for e, s in zip(exps, keys))/den for j in ix)
                a.append(linear(merged,w[p+'attention.out_weight']))
            z = [[x+y for x,y in zip(row, ar)] if yes else [0.0]*d
                 for row,ar,yes in zip(z,a,keep)]
            for t, yes in enumerate(keep):
                if yes:
                    n = ln(z[t], w[p+'norm2.weight'], w[p+'norm2.bias'], eps[l][1])
                    u = linear(n, w[p+'ffn.up_weight'], w[p+'ffn.up_bias'])
                    g = [x*0.5*erfc(-x/sqrt(2)) for x in u]
                    f = linear(g, w[p+'ffn.down_weight'], w[p+'ffn.down_bias'])
                    z[t] = [x+y for x,y in zip(z[t],f)]
        result.append([linear(ln(row,w['final_norm.weight'],w['final_norm.bias'],eps[-1]),
                              w['lm_head_weight']) if yes else [0.0]*cfg.vocab_size
                       for row,yes in zip(z,keep)])
    return result


def main():
    cfg = ClassicalConfig(vocab_size=8,max_context=5,embedding_dim=4,num_heads=2,
                          hidden_dim=6,num_layers=2,pad_id=7)
    m = ClassicalDecoderLM(cfg,seed=731,dtype=torch.float64)
    ids = [[1,3,7,4,2],[7,6,5,0,7],[7,7,7,7,7]]
    x = torch.tensor(ids,dtype=torch.long)
    weights = {n:p.detach().tolist() for n,p in m.named_parameters()}
    eps = [(b.norm1.eps,b.norm2.eps) for b in m.blocks]+[m.final_norm.eps]
    coefficients = [[[((b+1)*(t+2)*(j+3)%17-8)/11 for j in range(cfg.vocab_size)]
                      for t in range(cfg.max_context)] for b in range(len(ids))]
    ref = reference(ids, weights, cfg, eps)
    actual = m(x)
    err = (actual.detach()-torch.tensor(ref,dtype=torch.float64)).abs().max().item()
    assert err < 1e-11, err
    c = torch.tensor(coefficients,dtype=torch.float64)
    (actual*c).sum().backward()

    def objective():
        values = reference(ids,weights,cfg,eps)
        return fsum(v*coef for seq,cs in zip(values,coefficients)
                    for row,cr in zip(seq,cs) for v,coef in zip(row,cr))

    # up to three elements of each parameter tensor, restoring the values in the Python reference only.
    checks=[]
    step=1e-6
    for name,param in m.named_parameters():
        for flat_index in sorted({0,param.numel()//2,param.numel()-1}):
            ix = (flat_index,) if param.ndim==1 else divmod(flat_index,param.shape[1])
            w=weights[name]
            array=w if len(ix)==1 else w[ix[0]]
            pos=ix[-1]
            old=array[pos]
            array[pos]=old+step
            plus=objective()
            array[pos]=old-step
            minus=objective()
            array[pos]=old
            numerical=(plus-minus)/(2*step)
            analytical=param.grad[ix].item()
            error=abs(numerical-analytical)
            assert error < 2e-6+2e-5*abs(analytical),(name,ix,error)
            checks.append(dict(parameter=name,index=list(ix),autograd=analytical,
                               central_difference=numerical,abs_error=error))
    pad_logits=actual.detach()[x.eq(cfg.pad_id)]
    assert torch.count_nonzero(pad_logits)==0
    future=x.clone()
    future[0,4]=6
    assert torch.equal(m(future)[0,:4],actual.detach()[0,:4])
    payload=dict(status='PASS',method='scalar Python math, independent full-forward; central difference',
                 shape=list(actual.shape),max_forward_abs_error=err,step=step,
                 finite_difference_elements=len(checks),
                 max_gradient_abs_error=max(c['abs_error'] for c in checks),
                 pad_logits_zero=True,future_mutation_prefix_exact=True,checks=checks)
    report=Path(__file__).resolve().parents[1]/'artifacts/ch10_scalar_audit.json'
    report.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in payload.items() if k!='checks'},indent=2))

if __name__=='__main__':
    main()
