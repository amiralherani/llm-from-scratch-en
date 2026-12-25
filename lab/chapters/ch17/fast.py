"""Fast attention from Chapter 17, as written in the text.

    python fast.py            # from the lab/chapters/ch17 folder
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch16")]
from modern import (MODERN, Attention, bigram, build, causal_attention,  # noqa: E402
                    fit, rope_angles, rotate)


def saved_bytes(fn, *args):
    """How many bytes autograd saves for the backward pass when we run fn."""
    seen = {}

    def pack(t):
        seen[t.data_ptr(), t.numel(), t.dtype] = t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(*args)
    return sum(seen.values())


def sdpa_attention(q, k, v, key_mask=None):
    """Like causal_attention from Chapter 8, but with PyTorch's function. Does not return the weights."""
    if key_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True), None
    T = q.shape[-2]
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))
    allowed = allowed & key_mask[..., None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed), None


def online_attention(q, k, v, block=32):
    """Causal attention over blocks of keys, without a [T, T] score matrix."""
    T = q.shape[-2]
    scale = 1 / math.sqrt(q.shape[-1])
    m = torch.full(q.shape[:-1] + (1,), -math.inf)   # the largest score so far
    l = torch.zeros_like(m)                           # the sum of the exponentials so far
    acc = torch.zeros_like(q)                         # the sum of the weighted values
    rows = torch.arange(T)[:, None]
    for start in range(0, T, block):
        kb = k[..., start:start + block, :]
        vb = v[..., start:start + block, :]
        s = q @ kb.transpose(-2, -1) * scale         # [B, H, T, block]
        cols = torch.arange(start, start + kb.shape[-2])[None, :]
        s = s.masked_fill(cols > rows, -math.inf)
        m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
        fix = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        l = l * fix + p.sum(dim=-1, keepdim=True)
        acc = acc * fix + p @ vb
        m = m_new
    return acc / l


class FastAttention(Attention):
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
        out, weights = sdpa_attention(q, k, v, key_mask)   # the line that changed
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), weights


def use_fast(model):
    for block in model.blocks:
        block.attn.__class__ = FastAttention
    return model


def time_ms(fn, reps):
    """The mean time of a forward and backward pass, in milliseconds."""
    for _ in range(3):
        fn().sum().backward()
    start = time.perf_counter()
    for _ in range(reps):
        fn().sum().backward()
    return (time.perf_counter() - start) / reps * 1000


if __name__ == "__main__":
    torch.set_num_threads(1)
    for T in (128, 512, 1024, 2048):
        q, k, v = [torch.randn(1, 4, T, 16, requires_grad=True) for _ in range(3)]
        ours = lambda: causal_attention(q, k, v)[0]
        fast = lambda: sdpa_attention(q, k, v)[0]
        reps = 20 if T <= 512 else 5
        print(T, round(saved_bytes(ours) / 1e6, 2), round(saved_bytes(fast) / 1e6, 2),
              round(time_ms(ours, reps), 1), round(time_ms(fast, reps), 1))
