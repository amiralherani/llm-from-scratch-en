"""Weight quantization from Chapter 32, as written in the text.

    python quant.py       # from the lab/chapters/ch32 folder

Quantizes the fine-tuned model in several ways, and measures the size and the match on the validation questions.
"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch30"), str(CH / "ch29")]
import decode as D  # noqa: E402

S, C, E = D.S, D.C, D.E


def quantize(w, bits, group=None):
    """Integers, and a scale per group. group=None: a whole row."""
    Q = 2 ** (bits - 1) - 1
    R, n = w.shape
    g = n if group in (None, "tensor") else group
    x = F.pad(w, (0, (-n) % g)).reshape(R, -1, g)
    if group == "tensor":
        scale = x.abs().amax().reshape(1, 1, 1) / Q
    else:
        scale = x.abs().amax(-1, keepdim=True) / Q
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(x / scale), -Q, Q)
    return q.to(torch.int8), scale


def dequantize(q, scale, n):
    """From integers and scales back to a matrix of width n."""
    return (q.float() * scale).reshape(q.shape[0], -1)[:, :n]


def quantized(model, bits, group=None, which=lambda name: True):
    """A copy whose matrices were quantized, then back to float32."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 2 and which(name):
                q, scale = quantize(p, bits, group)
                p.copy_(dequantize(q, scale, p.shape[1]))
    return m.eval()


def size_bytes(model, bits=32, group=None):
    """Stored size: the integers, float32 scales, and vectors."""
    total = 0
    for p in model.parameters():
        if p.dim() < 2 or bits == 32:
            total += p.numel() * 4
            continue
        R, n = p.shape
        g = n if group in (None, "tensor") else group
        groups = 1 if group == "tensor" else R * -(-n // g)
        total += R * -(-n // g) * g * bits // 8 + groups * 4
    return total


def pack4(q):
    """Two four-bit numbers per byte: q from −7 to 7."""
    c = (q.flatten().to(torch.int16) + 7).to(torch.uint8)
    if len(c) % 2:
        c = torch.cat([c, torch.tensor([7], dtype=torch.uint8)])
    return c[0::2] | (c[1::2] << 4)


def unpack4(packed, n):
    """The inverse of pack4: the first n numbers."""
    low = (packed & 0x0F).to(torch.int16) - 7
    high = (packed >> 4).to(torch.int16) - 7
    return torch.stack([low, high], dim=1).flatten()[:n].to(torch.int8)


def answers(model, records):
    """Per question: was the top-token reply right?"""
    out = {}
    for r in records:
        reply = D.as_reply(*D.generate(model, D.ask(r), 12,
                                       temperature=0))
        out[E.key_of(r)] = E.R.verify(r, *reply)[0]
    return out


SCHEMES = {"int8/tensor": (8, "tensor"), "int8/row": (8, None),
           "int4/tensor": (4, "tensor"), "int4/row": (4, None),
           "int4/g32": (4, 32), "int3/g32": (3, 32), "int2/g32": (2, 32)}


if __name__ == "__main__":
    sft = S.load_sft()
    val = S.I.build()["val"]
    ref = answers(sft, val)
    print("fp32", size_bytes(sft), sum(ref.values()))
    for name, (bits, group) in SCHEMES.items():
        got = answers(quantized(sft, bits, group), val)
        gain = sum(got[k] > ref[k] for k in ref)
        loss = sum(got[k] < ref[k] for k in ref)
        print(name, size_bytes(sft, bits, group), sum(got.values()),
              gain, loss)
