"""The modern model from Chapter 16, in one class, as written in the text.

    python modern.py          # from the lab/chapters/ch16 folder
"""
import sys
import zlib
from pathlib import Path

import torch
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch15")]
from swiglu import FeedForward, SwiGLU, bigram, fit  # noqa: E402
from rope import causal_attention, rope_angles, rotate  # noqa: E402
from rmsnorm import RMSNorm  # noqa: E402
from norm import LayerNorm  # noqa: E402


class Attention(nn.Module):
    def __init__(self, d, n_heads, n_kv, rope=True):
        super().__init__()
        self.n_heads, self.d_h, self.rope = n_heads, d // n_heads, rope
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.W_v = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def forward(self, x, key_mask=None, offset=0):
        B, T, d = x.shape
        heads = lambda z: z.view(B, T, -1, self.d_h).transpose(1, 2)
        q = heads(self.W_q(x))
        k = heads(self.W_k(x))
        v = heads(self.W_v(x))
        if self.rope:
            cos, sin = rope_angles(T, self.d_h, offset)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        group = self.n_heads // k.shape[1]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        if key_mask is not None:
            key_mask = key_mask[:, None, :]
        out, weights = causal_attention(q, k, v, key_mask)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), weights

class ModernBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d"]
        Norm = RMSNorm if cfg["norm"] == "rms" else LayerNorm
        self.norm1, self.norm2 = Norm(d), Norm(d)
        self.attn = Attention(d, cfg["n_heads"], cfg["n_kv"],
                              cfg["pos"] == "rope")
        if cfg["ffn"] == "swiglu":
            self.ffn = SwiGLU(d, cfg["f"])
        else:
            self.ffn = FeedForward(d, cfg["f"])

    def forward(self, x, key_mask=None, offset=0):
        a, _ = self.attn(self.norm1(x), key_mask, offset)
        x = x + a
        return x + self.ffn(self.norm2(x))

class ModernLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.emb = nn.Embedding(cfg["V"], cfg["d"])
        if cfg["pos"] == "table":
            self.pos = nn.Embedding(cfg["T_max"], cfg["d"])
        self.blocks = nn.ModuleList(
            [ModernBlock(cfg) for _ in range(cfg["L"])])
        Norm = RMSNorm if cfg["norm"] == "rms" else LayerNorm
        self.norm = Norm(cfg["d"])
        self.head = nn.Linear(cfg["d"], cfg["V"], bias=False)

    def forward(self, x, key_mask=None, offset=0):
        h = self.emb(x)
        if self.cfg["pos"] == "table":
            T = x.shape[1]
            h = h + self.pos(torch.arange(offset, offset + T))
        for block in self.blocks:
            h = block(h, key_mask, offset)
        return self.head(self.norm(h))

MODERN = dict(V=768, d=64, n_heads=4, n_kv=2, f=172, L=2, T_max=128,
              norm="rms", pos="rope", ffn="swiglu")
CLASSICAL = dict(MODERN, n_kv=4, f=256, norm="layer", pos="table",
                 ffn="gelu")


def init_by_name(model, seed=2026, std=0.02):
    for name, p in model.named_parameters():
        with torch.no_grad():
            if p.dim() == 2:
                key = seed * 100_003 + zlib.crc32(name.encode())
                g = torch.Generator().manual_seed(key)
                p.copy_(torch.randn(p.shape, generator=g) * std)
            elif name.endswith("bias"):
                p.zero_()
            else:
                p.fill_(1.0)
    return model

def build(cfg, seed=2026, **change):
    return init_by_name(ModernLM(dict(cfg, **change)), seed)


VARIANTS = {"classical": CLASSICAL, "modern": MODERN,
            "+rms": dict(CLASSICAL, norm="rms"),
            "+rope": dict(CLASSICAL, pos="rope"),
            "+gqa": dict(CLASSICAL, n_kv=2),
            "+swiglu": dict(CLASSICAL, ffn="swiglu", f=172),
            "-rms": dict(MODERN, norm="layer"),
            "-rope": dict(MODERN, pos="table"),
            "-gqa": dict(MODERN, n_kv=4),
            "-swiglu": dict(MODERN, ffn="gelu", f=256)}
SEEDS = (2026, 2027, 2028)


def compare(names, seeds=SEEDS):
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for name in names:
            history, best, _ = fit(build(VARIANTS[name], seed), data, epochs=40, patience=3)
            out[name, seed] = (best, history[best][2])
    return out


if __name__ == "__main__":
    for name, cfg in VARIANTS.items():
        print(name, sum(p.numel() for p in build(cfg).parameters()))
    for k, v in compare(list(VARIANTS)).items():
        print(k, v[0], round(v[1], 3))
