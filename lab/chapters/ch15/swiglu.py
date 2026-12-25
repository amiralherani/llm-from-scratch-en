"""The gated feed-forward network (SwiGLU) from Chapter 15, as written in the text.

    python swiglu.py          # from the lab/chapters/ch15 folder
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch14")]
from gqa import bigram, fit, make_kv  # noqa: E402
from ffn import FeedForward  # noqa: E402


class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def ffn_params(kind, d, f):
    return 3 * d * f if kind == "swiglu" else 2 * d * f + f + d


def use_ffn(model, kind, f, seed=2026):
    """Puts a new feed-forward network in each block, with numbers from its own generator.

    So nothing else in the model changes, and all the arms start from the same numbers
    outside the feed-forward network.
    """
    g = torch.Generator().manual_seed(seed)
    d = model.emb.embedding_dim
    for block in model.blocks:
        ffn = SwiGLU(d, f) if kind == "swiglu" else FeedForward(d, f)
        with torch.no_grad():
            for p in ffn.parameters():
                if p.dim() == 2:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
                else:
                    p.zero_()
        block.ffn = ffn
    return model


ARMS = (("gelu", 256), ("gelu", 384), ("swiglu", 172), ("swiglu", 256))


def make_ffn(kind, f, seed=2026):
    """Chapter 14's model (RMSNorm, RoPE and GQA with two heads), with a feed-forward network of kind kind and width f."""
    return use_ffn(make_kv(2, seed), kind, f, seed)


def compare(seeds=(2026, 2027, 2028), arms=ARMS):
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for kind, f in arms:
            history, best, _ = fit(make_ffn(kind, f, seed), data, epochs=40, patience=3)
            out[kind, f, seed] = (best, history[best][2])
    return out


if __name__ == "__main__":
    for kind, f in ARMS:
        model = make_ffn(kind, f)
        print(kind, f, ffn_params(kind, 64, f), sum(p.numel() for p in model.parameters()))
    for k, v in compare().items():
        print(k, v[0], round(v[1], 3))
