"""The first complete language transformer, from Chapter 10, as written in the text.

    python transformer.py     # from the lab/chapters/ch10 folder
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / f"ch{n:02d}") for n in (1, 2, 3, 5, 6, 8, 9)]
from norm import LayerNorm  # noqa: E402
from causal import MultiHeadAttention  # noqa: E402
from ffn import FeedForward  # noqa: E402
import bigram  # noqa: E402


class Block(nn.Module):
    def __init__(self, d, n_heads, f, residual=True):
        super().__init__()
        self.residual = residual
        self.norm1 = LayerNorm(d)
        self.attn = MultiHeadAttention(d, n_heads)
        self.norm2 = LayerNorm(d)
        self.ffn = FeedForward(d, f)

    def forward(self, x, key_mask=None):
        a, _ = self.attn(self.norm1(x), key_mask)
        x = x + a if self.residual else a
        m = self.ffn(self.norm2(x))
        return x + m if self.residual else m


class ClassicalLM(nn.Module):
    def __init__(self, V=768, T_max=128, d=64, n_heads=4, f=256, L=2,
                 residual=True):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(T_max, d)
        self.blocks = nn.ModuleList(
            [Block(d, n_heads, f, residual) for _ in range(L)])
        self.norm = LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, x, key_mask=None):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        for block in self.blocks:
            h = block(h, key_mask)
        return self.head(self.norm(h))


RENAME = {"emb.weight": "token_embedding.weight", "pos.weight": "position_weight",
          "head.weight": "lm_head_weight", "norm.weight": "final_norm.weight",
          "norm.bias": "final_norm.bias", "attn.W_q.weight": "attention.qkv.q_weight",
          "attn.W_k.weight": "attention.qkv.k_weight", "attn.W_v.weight": "attention.qkv.v_weight",
          "attn.W_o.weight": "attention.out_weight", "ffn.up.weight": "ffn.up_weight",
          "ffn.up.bias": "ffn.up_bias", "ffn.down.weight": "ffn.down_weight",
          "ffn.down.bias": "ffn.down_bias"}


def project_name(name):
    """The parameter's name in our model -> its name in the project's ClassicalDecoderLM."""
    if name in RENAME:
        return RENAME[name]
    block, i, rest = name.split(".", 2)          # like blocks.0.attn.W_q.weight
    return f"{block}.{i}.{RENAME.get(rest, rest)}"


def train_steps(model, data, steps, lr=3e-3):
    """Training with Chapter 5's batches, then the loss on the whole training split."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    done, epoch = 0, 0
    while done < steps:
        epoch += 1
        for x, y, mask in bigram.batches(data["train"], seed=2026 + epoch):
            s, n = bigram.nll(model(x, mask), y)
            opt.zero_grad()
            (s / n).backward()
            opt.step()
            done += 1
            if done == steps:
                break
    return bigram.evaluate(model, data["train"])


def residual_experiment(L=8, steps=200, seed=2026):
    """Section 10.5: how much of the input is left after L random blocks, and how much the model learns."""
    data = bigram.load_data()
    x, _, mask = next(bigram.batches(data["train"]))
    result = {}
    for residual in (True, False):
        torch.manual_seed(seed)
        model = ClassicalLM(L=L, residual=residual)
        with torch.no_grad():
            h0 = model.emb(x) + model.pos(torch.arange(x.shape[1]))
            h = h0
            for block in model.blocks:
                h = block(h)
            kept = F.cosine_similarity(h0[mask], h[mask], dim=-1).mean().item()
        result[residual] = (kept, train_steps(model, data, steps))
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = ClassicalLM()
    print(sum(p.numel() for p in model.parameters()))
    for residual, (kept, loss) in residual_experiment().items():
        print(residual, round(kept, 2), round(loss, 2))
