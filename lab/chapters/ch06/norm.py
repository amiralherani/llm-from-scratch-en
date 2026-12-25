"""Layer normalization from Chapter 6, as written in the text.

    python norm.py            # from the lab/chapters/ch06 folder
"""
import math

import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * x_hat + self.bias


def stack(n_layers, normalize, d=64, seed=2026):
    """The experiment of Sections 6.1 and 6.5: layers that add x @ W to x.

    Returns the length of what each layer receives, and the length of x at the end.
    """
    torch.manual_seed(seed)
    Ws = [torch.randn(d, d) / math.sqrt(d) for _ in range(n_layers)]
    x = torch.randn(8, d) * 0.02
    norm, seen = LayerNorm(d), []
    with torch.no_grad():
        for W in Ws:
            h = norm(x) if normalize else x
            seen.append(h.norm(dim=-1).mean().item())
            x = x + h @ W
    return seen, x.norm(dim=-1).mean().item()


def rms_norm(x, eps=1e-5):
    """Exercise 8: normalizing by the root mean square, without subtracting the mean (Chapter 12)."""
    return x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)


if __name__ == "__main__":
    for normalize in (False, True):
        seen, end = stack(16, normalize)
        print(normalize, [round(s, 2) for s in seen[::4]], round(end, 1))
