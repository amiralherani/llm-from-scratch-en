"""Grouped-query attention (GQA) from Chapter 14, as written in the text.

    python gqa.py             # from the lab/chapters/ch14 folder
"""
import sys
from pathlib import Path

import torch
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch13")]
from rope import (RopeAttention, bigram, causal_attention, fit,  # noqa: E402
                  make, rope_angles, rotate)


class GroupedAttention(RopeAttention):
    def forward(self, x, key_mask=None, offset=0):
        B, T, d = x.shape
        d_h = d // self.n_heads
        q = self.split(self.W_q(x))                     # [B, H, T, d_h]
        k = self.W_k(x).view(B, T, -1, d_h).transpose(1, 2)
        v = self.W_v(x).view(B, T, -1, d_h).transpose(1, 2)
        cos, sin = rope_angles(T, d_h, offset)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        group = self.n_heads // k.shape[1]
        k = k.repeat_interleave(group, dim=1)           # [B, H, T, d_h]
        v = v.repeat_interleave(group, dim=1)
        if key_mask is not None:
            key_mask = key_mask[:, None, :]
        out, weights = causal_attention(q, k, v, key_mask)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), weights


def use_gqa(model, n_kv):
    """Keeps the first head of each group from the K and V matrices, and touches no other parameter."""
    for block in model.blocks:
        attn = block.attn
        d, H = attn.W_k.in_features, attn.n_heads
        d_h, group = d // H, H // n_kv
        keep = torch.cat([torch.arange(g * group * d_h, g * group * d_h + d_h)
                          for g in range(n_kv)])
        for name in ("W_k", "W_v"):
            old = getattr(attn, name)
            new = nn.Linear(d, n_kv * d_h, bias=False)
            with torch.no_grad():
                new.weight.copy_(old.weight[keep])
            setattr(attn, name, new)
        attn.__class__ = GroupedAttention
    return model


def make_kv(n_kv, seed=2026, L=2):
    """Chapter 13's model (RMSNorm and RoPE), with n_kv heads for K and V."""
    model = make("rope", seed, L=L)
    return use_gqa(model, n_kv) if n_kv != model.blocks[0].attn.n_heads else model


def kv_cache_bytes(layers, n_kv, d_h, tokens, bytes_per_number=2):
    """The size of the key-value memory for one text: K and V for each layer and each token."""
    return 2 * layers * n_kv * d_h * tokens * bytes_per_number


def compare(seeds=(2026, 2027, 2028), kvs=(4, 2, 1)):
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for n_kv in kvs:
            model = make_kv(n_kv, seed)
            history, best, _ = fit(model, data, epochs=40, patience=3)
            out[n_kv, seed] = (best, history[best][2])
    return out


if __name__ == "__main__":
    for n_kv in (4, 2, 1):
        print(n_kv, sum(p.numel() for p in make_kv(n_kv).parameters()))
    for k, v in compare().items():
        print(k, v[0], round(v[1], 3))
