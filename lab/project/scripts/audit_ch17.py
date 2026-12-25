"""CH17 independent scalar oracle: Python floats, causal GQA and finite differences."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from arabic_llm.efficient_attention import efficient_grouped_causal_attention

B, HQ, HK, T, DH, DV = 2, 4, 2, 5, 3, 2
MASK = [[False, True, False, True, True], [False] * T]
SHAPES = [(B, HQ, T, DH), (B, HK, T, DH), (B, HK, T, DV)]
SIZES = [math.prod(shape) for shape in SHAPES]
TOTAL = sum(SIZES)
POINT = [math.sin(1.73 * (i + 1)) * 0.47 for i in range(TOTAL)]
COEFF = [math.cos(0.21 * (i + 1)) for i in range(B * HQ * T * DV)]


def scalar_context(flat: list[float]) -> list[float]:
    # we use an independent numeric computation without any PyTorch tensor operations or softmax.
    q, k, v = flat[:SIZES[0]], flat[SIZES[0]:sum(SIZES[:2])], flat[sum(SIZES[:2]):]
    out = []
    for b in range(B):
        for h in range(HQ):
            group = h // (HQ // HK)
            for t in range(T):
                allowed = [j for j in range(t + 1) if MASK[b][t] and MASK[b][j]]
                if not allowed:
                    out.extend([0.] * DV)
                    continue
                scores = [sum(q[((b * HQ + h) * T + t) * DH + d] *
                              k[((b * HK + group) * T + j) * DH + d]
                              for d in range(DH)) / math.sqrt(DH) for j in allowed]
                exps = [math.exp(s - max(scores)) for s in scores]
                denom = sum(exps)
                out.extend(sum(w * v[((b * HK + group) * T + j) * DV + d]
                               for j, w in zip(allowed, exps)) / denom for d in range(DV))
    return out


def objective(flat: list[float]) -> float:
    return math.fsum(a * b for a, b in zip(scalar_context(flat), COEFF))


def max_abs(a, b):
    return max(abs(x-y) for x, y in zip(a,b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/ch17_scalar_audit.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    h = 1e-6
    fd = []
    for i in range(TOTAL):
        plus, minus = POINT.copy(), POINT.copy()
        plus[i] += h
        minus[i] -= h
        fd.append((objective(plus) - objective(minus)) / (2*h))
    oracle = scalar_context(POINT)
    comparisons = []
    for backend in ('reference','sdpa_math','sdpa_auto','online'):
        for size in ((1,2,3,8) if backend == 'online' else (3,)):
            flat = torch.tensor(POINT,dtype=torch.float64,requires_grad=True)
            q,k,v = [a.reshape(shape) for a,shape in zip(flat.split(SIZES),SHAPES)]
            context = efficient_grouped_causal_attention(q,k,v,valid_mask=torch.tensor(MASK),backend=backend,block_size=size)
            assert tuple(context.shape) == (B,HQ,T,DV)
            loss = (context.reshape(-1)*torch.tensor(COEFF,dtype=torch.float64)).sum()
            grad, = torch.autograd.grad(loss,flat)
            values, grads = context.detach().reshape(-1).tolist(), grad.tolist()
            err, graderr = max_abs(values,oracle), max_abs(grads,fd)
            assert err < 1e-12 and graderr < 1e-8, (backend,size,err,graderr)
            for b in range(B):
                for t in range(T):
                    if not MASK[b][t]:
                        assert torch.count_nonzero(context[b,:,t]) == 0
            comparisons.append(dict(backend=backend,block_size=size,forward_max_abs_error=err,
                                    finite_difference_max_abs_error=graderr))
    report = dict(chapter=17,method='independent Python scalar oracle and central finite differences',
                  shapes=SHAPES,mask=MASK,dtype='float64',fd_epsilon=h,fd_coordinates=TOTAL,
                  scalar_objective=objective(POINT),comparisons=comparisons,status='PASS')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
