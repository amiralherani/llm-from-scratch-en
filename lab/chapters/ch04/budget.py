"""Counting parameters, memory and compute from Chapter 4, as written in the text.

    python budget.py           # from the lab/chapters/ch04 folder
"""
import json
from math import prod
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
NAMES = ("tiny_frozen", "reference_frozen", "reference_planned")


def load(name):
    return json.loads((LAB / f"project/configs/model/{name}.json").read_text(encoding="utf-8"))


def shapes(cfg):
    V, d, f = cfg["vocab_size"], cfg["d_model"], cfg["ffn_hidden_dim"]
    k = cfg["n_kv_heads"] * cfg["head_dim"]
    out = {"embedding": (V, d), "final_norm": (d,)}
    for i in range(cfg["n_layers"]):
        block = {"Q": (d, d), "K": (d, k), "V": (d, k), "O": (d, d),
                 "gate": (d, f), "up": (d, f), "down": (f, d),
                 "norm1": (d,), "norm2": (d,)}
        for name, shape in block.items():
            out[f"block{i}.{name}"] = shape
    return out


def by_part(cfg):
    parts = {"embedding": 0, "attention": 0, "ffn": 0, "norm": 0}
    for name, shape in shapes(cfg).items():
        last = name.split(".")[-1]
        if last in ("Q", "K", "V", "O"):
            parts["attention"] += prod(shape)
        elif last in ("gate", "up", "down"):
            parts["ffn"] += prod(shape)
        elif "norm" in last:
            parts["norm"] += prod(shape)
        else:
            parts["embedding"] += prod(shape)
    return parts


def forward_flops(cfg, T, B=1):
    d, f, V = cfg["d_model"], cfg["ffn_hidden_dim"], cfg["vocab_size"]
    H, dh = cfg["n_q_heads"], cfg["head_dim"]
    k = cfg["n_kv_heads"] * dh
    projections = 2 * B * T * (d * d + 2 * d * k + d * d)
    attention = 2 * 2 * B * H * T * T * dh
    ffn = 2 * B * T * 3 * d * f
    head = 2 * B * T * d * V
    return cfg["n_layers"] * (projections + attention + ffn) + head, attention


def attention_share(cfg, T):
    total, attention = forward_flops(cfg, T)
    return attention * cfg["n_layers"] / total


if __name__ == "__main__":
    for name in NAMES:
        cfg = load(name)
        print(name, sum(by_part(cfg).values()), by_part(cfg))
    ref = load("reference_frozen")
    print("flops T=1024:", forward_flops(ref, 1024)[0])
