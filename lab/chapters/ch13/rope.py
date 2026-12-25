"""Rotary position embedding (RoPE) from Chapter 13, as written in the text.

    python rope.py            # from the lab/chapters/ch13 folder
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch12")]
from rmsnorm import (ClassicalLM, bigram, fit, init_small,  # noqa: E402
                     use_rmsnorm)
from transformer import Block  # noqa: E402
from causal import MultiHeadAttention, causal_attention  # noqa: E402


def rope_angles(T, d_h, offset=0, base=10000.0):
    i = torch.arange(d_h // 2)
    theta = base ** (-2 * i / d_h)                # [d_h/2]
    m = torch.arange(offset, offset + T)          # [T]
    angles = m[:, None] * theta[None, :]          # [T, d_h/2]
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    pairs = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return pairs.flatten(-2)


class RopeAttention(MultiHeadAttention):
    def forward(self, x, key_mask=None, offset=0):
        B, T, d = x.shape
        q = self.split(self.W_q(x))
        k = self.split(self.W_k(x))
        v = self.split(self.W_v(x))
        cos, sin = rope_angles(T, d // self.n_heads, offset)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if key_mask is not None:
            key_mask = key_mask[:, None, :]
        out, weights = causal_attention(q, k, v, key_mask)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), weights


class RopeBlock(Block):
    def forward(self, x, key_mask=None, offset=0):
        a, _ = self.attn(self.norm1(x), key_mask, offset)
        x = x + a
        return x + self.ffn(self.norm2(x))


class RopeLM(ClassicalLM):
    def forward(self, x, key_mask=None, offset=0):
        h = self.emb(x)
        for block in self.blocks:
            h = block(h, key_mask, offset)
        return self.head(self.norm(h))


def use_rope(model):
    """Removes the position table, and rotates Q and K in each block. Touches no other parameter."""
    del model.pos
    model.__class__ = RopeLM
    for block in model.blocks:
        block.__class__ = RopeBlock
        block.attn.__class__ = RopeAttention
    return model


class NoPosLM(ClassicalLM):
    def forward(self, x, key_mask=None):
        h = self.emb(x)
        for block in self.blocks:
            h = block(h, key_mask)
        return self.head(self.norm(h))


def use_nope(model):
    del model.pos
    model.__class__ = NoPosLM
    return model


def make(kind, seed=2026, V=768, T_max=128, L=2):
    """Chapter 12's model (pre-norm RMSNorm): with the position table, without positions, or with RoPE."""
    torch.manual_seed(seed)
    model = init_small(use_rmsnorm(ClassicalLM(V=V, T_max=T_max, L=L)))
    if kind == "none":
        use_nope(model)
    if kind == "rope":
        use_rope(model)
    return model


def shift_batch(n, T, g, V=16, K=3):
    """The Section 13.5 task: the target at position t is the token at position t - K."""
    x = torch.randint(0, V, (n, T), generator=g)
    y = torch.full_like(x, -100)
    y[:, K:] = x[:, :-K]
    return x, y


def shift_task(kind, seed=2026, steps=400, T=32, K=3, test_T=64):
    """Trains on texts of length T, and measures the accuracy before T and after it."""
    torch.set_num_threads(1)
    V = 16
    model = make(kind, seed, V=V, T_max=test_T)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = shift_batch(32, T, g, V, K)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = shift_batch(256, test_T, torch.Generator().manual_seed(1), V, K)
    with torch.no_grad():
        right = model(x).argmax(-1) == y
    return right[:, K:T].float().mean().item(), right[:, T:].float().mean().item()


def compare(seeds=(2026, 2027, 2028), kinds=("table", "none", "rope"), lr=3e-3):
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for kind in kinds:
            model = make(kind, seed)
            history, best, _ = fit(model, data, epochs=40, lr=lr, patience=3)
            out[kind, seed] = (best, history[best][2])
    return out


@torch.no_grad()
def after_another(model, seqs, prefix=None):
    """The loss of each text alone, then its loss after another text in the same context.

    prefix: if given, we take only the first prefix tokens of the first text (Exercise 8).
    """
    from mini_batch import make_batch
    from mini_bpe import BOS, EOS
    totals, count, longest = [0.0, 0.0], 0, 0
    for a, b in zip(seqs[:-1], seqs[1:]):
        a = a[:prefix] if prefix else a
        x, y, _ = make_batch([b])
        s, n = bigram.nll(model(x), y)
        x2, y2, _ = make_batch([a + [EOS, BOS] + b])
        start = len(a) + 2
        s2, n2 = bigram.nll(model(x2)[:, start:], y2[:, start:])
        assert n == n2
        totals[0] += s.item()
        totals[1] += s2.item()
        count += n
        longest = max(longest, x2.shape[1])
    return totals[0] / count, totals[1] / count, longest


if __name__ == "__main__":
    print(sum(p.numel() for p in make("rope").parameters()))
    for kind in ("table", "none", "rope"):
        print(kind, [round(a, 2) for a in shift_task(kind)])
    for k, v in compare().items():
        print(k, v[0], round(v[1], 3))
