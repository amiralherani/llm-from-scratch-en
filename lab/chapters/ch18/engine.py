"""The training data engine from Chapter 18, as written in the text.

    python engine.py          # from the lab/chapters/ch18 folder: builds the token files and checks them
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB / "chapters/ch17")]
from fast import (MODERN, FastAttention, bigram, build, rope_angles,  # noqa: E402
                  rotate)
from bigram import BOS, EOS, MERGES, encode, split_by_group  # noqa: E402

CORPUS = LAB / "project/data/ch02/corpus.jsonl"
STORE = LAB / "data/tokens"
SPLITS = ("train", "val", "test")
IGNORE = -100


def iter_docs(path):
    """Gives the documents one after another, without reading the whole file."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def plan(path):
    """The first pass: an ID for each group, and a fingerprint for each document, not the texts."""
    groups, first = set(), {}
    for doc in iter_docs(path):
        groups.add((doc["language"], doc["group_id"]))
        key = digest(doc["text"])
        first[key] = min(first.get(key, doc["id"]), doc["id"])
    light = [{"language": lang, "group_id": g}
             for lang, g in sorted(groups)]
    where = {d["group_id"]: name
             for name, part in split_by_group(light).items()
             for d in part}
    return where, first


def build_store(path, out):
    """The second pass: each document is tokenized once and written as two bytes per token."""
    out.mkdir(parents=True, exist_ok=True)
    where, first = plan(path)
    files = {s: open(out / f"{s}.bin", "wb") for s in SPLITS}
    for doc in iter_docs(path):
        if first[digest(doc["text"])] != doc["id"]:
            continue                                  # an exact duplicate
        ids = [BOS] + encode(doc["text"], MERGES) + [EOS]
        split = where[doc["group_id"]]
        np.array(ids, dtype=np.uint16).tofile(files[split])
    for f in files.values():
        f.close()


def read(split, store=STORE):
    """Opens the token file without loading it."""
    return np.memmap(store / f"{split}.bin", dtype=np.uint16, mode="r")


def chunk_batches(tokens, T=128, size=6, seed=None, shift=False):
    """Windows of length T from the stream, without overlap. With a seed: shuffled, and with an offset if we ask."""
    g = torch.Generator().manual_seed(0 if seed is None else seed)
    start = int(torch.randint(T, (1,), generator=g)) if shift else 0
    n = (len(tokens) - 1 - start) // T
    if seed is None:
        order = torch.arange(n)
    else:
        order = torch.randperm(n, generator=g)
    for i in range(0, n, size):
        rows = [tokens[start + j * T: start + j * T + T + 1]
                for j in order[i:i + size].tolist()]
        chunk = torch.from_numpy(np.stack(rows).astype(np.int64))
        x, y = chunk[:, :-1], chunk[:, 1:].clone()
        y[y == BOS] = IGNORE
        yield x, y


def doc_mask(x):
    """Lets a position see what comes before it in its own document only."""
    doc = (x == BOS).cumsum(dim=1)
    T = x.shape[1]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    return (doc[:, :, None] == doc[:, None, :]) & causal


class DocAttention(FastAttention):
    """Like FastAttention, but the mask is [B, T, T]: who sees whom."""

    def forward(self, x, allowed=None, offset=0):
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
        if allowed is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed[:, None])
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), None


def use_doc(model):
    for block in model.blocks:
        block.attn.__class__ = DocAttention
    return model


def fit_batches(model, batches, val, epochs=40, lr=3e-3,
                patience=3, masked=False):
    """fit from Chapter 11, with the batches as a function that we pass in."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=0.01)
    model.eval()
    best_val, best_epoch = bigram.evaluate(model, val), 0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(2026 + epoch):
            mask = doc_mask(x) if masked else None
            s, n = bigram.nll(model(x, mask), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        val_loss = bigram.evaluate(model, val)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return best_epoch, best_val


def arms(data, tokens):
    """The five arms of Section 18.7: the batches, and whether we use the document mask."""
    def docs(seed):
        for x, y, _ in bigram.batches(data["train"], seed=seed):
            yield x, y
    return {"docs": (docs, False),
            "ordered": (lambda s: chunk_batches(tokens), False),
            "chunks": (lambda s: chunk_batches(tokens, seed=s), False),
            "shift": (lambda s: chunk_batches(tokens, seed=s,
                                               shift=True), False),
            "mask": (lambda s: chunk_batches(tokens, seed=s,
                                              shift=True), True)}


def compare(seeds=(2026, 2027, 2028)):
    torch.set_num_threads(1)
    data = bigram.load_data()
    tokens = read("train")
    best = {}
    for seed in seeds:
        for name, (batches, masked) in arms(data, tokens).items():
            model = use_doc(build(MODERN, seed))
            best[name, seed] = fit_batches(model, batches, data["val"],
                                     masked=masked)
    return best


if __name__ == "__main__":
    build_store(CORPUS, STORE)
    for s in SPLITS:
        tokens = read(s)
        print(s, len(tokens), int((tokens == BOS).sum()))
