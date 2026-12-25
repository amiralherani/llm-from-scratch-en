"""Independent scalar LayerNorm and analytical gradient audit, no reference layer.

Compare against the educational PyTorch module on CPU FP64. Finite differences
check the scalar objective independently of torch.autograd.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from arabic_llm.normalization import LayerNorm


def scalar_forward(rows, gamma, beta, eps):
    """Plain Python: no torch operations, no vectorized normalization API."""
    result, standardized, rstd = [], [], []
    for row in rows:
        d = len(row)
        mu = math.fsum(row) / d
        centered = [x - mu for x in row]
        var = math.fsum(x*x for x in centered) / d
        r = 1.0 / math.sqrt(var + eps)
        h = [x*r for x in centered]
        standardized.append(h)
        rstd.append(r)
        result.append([g*x+b for g, x, b in zip(gamma, h, beta)])
    return result, standardized, rstd


def scalar_backward(rows, gamma, beta, eps, upstream):
    """Analytical derivative of the same scalar objective sum(y * upstream)."""
    _, hats, rs = scalar_forward(rows, gamma, beta, eps)
    dx = []
    for h, r, g in zip(hats, rs, upstream):
        a = [u*w for u, w in zip(g, gamma)]
        mean_a = math.fsum(a) / len(a)
        mean_ah = math.fsum(i*j for i, j in zip(a, h)) / len(a)
        dx.append([r*(ai-mean_a-hi*mean_ah) for ai, hi in zip(a, h)])
    dgamma = [math.fsum(g[j]*h[j] for g, h in zip(upstream, hats))
              for j in range(len(gamma))]
    dbeta = [math.fsum(g[j] for g in upstream) for j in range(len(beta))]
    return dx, dgamma, dbeta


def objective(rows, gamma, beta, eps, upstream):
    y, _, _ = scalar_forward(rows, gamma, beta, eps)
    return math.fsum(v*g for row,grow in zip(y,upstream) for v,g in zip(row,grow))


def max_error(x, y):
    return float((x - torch.tensor(y, dtype=torch.float64)).abs().max().item())


def main():
    torch.set_num_threads(1)
    rows = [[2.0,4.0,6.0,8.0], [1.0,1.0,1.0,1.0], [-2.0,3.5,-0.5,1.5]]
    gamma = [0.7,1.3,-0.4,2.1]
    beta = [-0.2,0.3,0.1,-0.7]
    upstream = [[0.5,-1.0,0.8,1.4],[-0.1,0.3,-0.6,0.2],[2.0,0.4,-0.9,0.3]]
    eps = 1e-5
    yref, _, _ = scalar_forward(rows, gamma, beta, eps)
    dx, dgamma, dbeta = scalar_backward(rows, gamma, beta, eps, upstream)
    module = LayerNorm(4, eps=eps, dtype=torch.float64)
    with torch.no_grad():
        module.weight.copy_(torch.tensor(gamma,dtype=torch.float64))
        module.bias.copy_(torch.tensor(beta,dtype=torch.float64))
    x = torch.tensor(rows,dtype=torch.float64,requires_grad=True)
    y = module(x)
    (y * torch.tensor(upstream,dtype=torch.float64)).sum().backward()
    errors = {"output":max_error(y.detach(),yref), "input_gradient":max_error(x.grad,dx),
              "gamma_gradient":max_error(module.weight.grad,dgamma),
              "beta_gradient":max_error(module.bias.grad,dbeta)}
    for key,error in errors.items():
        assert error <= 1e-10, (key,error)
        print(f"PASS {key}: max_abs_error={error:.12e}")
    # A scalar numerical derivative uses the independent implementation, not
    # autograd. h=1e-6 balances truncation and round-off here, not universally.
    h = 1e-6
    fd_errors = []
    for r,row in enumerate(rows):
        for j in range(len(row)):
            plus = [a.copy() for a in rows]
            minus = [a.copy() for a in rows]
            plus[r][j] += h
            minus[r][j] -= h
            fd = (objective(plus,gamma,beta,eps,upstream)-objective(minus,gamma,beta,eps,upstream))/(2*h)
            fd_errors.append(abs(fd-dx[r][j]))
    assert max(fd_errors) <= 1e-5, max(fd_errors)
    print(f"PASS finite_difference_dx: max_abs_error={max(fd_errors):.12e}, h={h}")
    print("PASS independent scalar forward/backward and finite differences; no training or corpus access")


if __name__ == "__main__":
    main()
