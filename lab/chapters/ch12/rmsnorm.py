"""Root mean square normalization from Chapter 12, as written in the text.

    python rmsnorm.py         # from the lab/chapters/ch12 folder
"""
import sys
from pathlib import Path

import torch
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch11"), str(CH / "ch06")]
from training import ClassicalLM, bigram, fit, init_small  # noqa: E402
from transformer import Block  # noqa: E402


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        rms = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x / rms)


def use_rmsnorm(model):
    """Replaces every layer normalization in the model with RMSNorm, and touches nothing else."""
    d = model.emb.embedding_dim
    for block in model.blocks:
        block.norm1, block.norm2 = RMSNorm(d), RMSNorm(d)
    model.norm = RMSNorm(d)
    return model


class PostNormBlock(Block):
    """Normalization after the addition, as in the original transformer."""
    def forward(self, x, key_mask=None):
        a, _ = self.attn(x, key_mask)
        x = self.norm1(x + a)
        return self.norm2(x + self.ffn(x))


def use_postnorm(model):
    """Post-norm blocks with the same parameters, and no final normalization, since the last block normalizes."""
    for block in model.blocks:
        block.__class__ = PostNormBlock
    model.norm = nn.Identity()
    return model


def make(kind, seed=2026, L=2):
    torch.manual_seed(seed)
    model = ClassicalLM(L=L)
    if kind == "rms":
        use_rmsnorm(model)
    if kind == "post":
        use_postnorm(model)
    return init_small(model)


def compare(kinds=("layer", "rms"), seeds=(2026, 2027, 2028), L=2, lr=3e-3):
    """The best validation loss for each kind and seed, with Chapter 11's training."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for kind in kinds:
        for seed in seeds:
            model = make(kind, seed, L)
            history, best, _ = fit(model, data, epochs=40, lr=lr, patience=3)
            out[kind, seed] = (best, history[best][2])
    return out


def grad_by_block(kind, L=8, seed=2026):
    """The length of each block's parameter gradient on the first batch, before any update."""
    data = bigram.load_data()
    model = make(kind, seed, L)
    x, y, mask = next(bigram.batches(data["train"], seed=2027))
    s, n = bigram.nll(model(x, mask), y)
    (s / n).backward()
    return [torch.cat([p.grad.flatten() for p in b.parameters()]).norm().item()
            for b in model.blocks]


if __name__ == "__main__":
    print(sum(p.numel() for p in make("rms").parameters()))
    for k, v in compare().items():
        print(k, v[0], round(v[1], 3))
