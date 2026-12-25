"""The batch and the learning experiment from Chapter 3, as written in the text.

    python mini_batch.py      # from the lab/chapters/ch03 folder
"""
import json
import sys
from pathlib import Path

import torch

LAB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB / "chapters/ch01"), str(LAB / "chapters/ch02")]
from mini_bpe import BOS, EOS, PAD, encode  # noqa: E402
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

IGNORE = -100
MERGES = [tuple(p) for p in json.loads(
    (LAB / "project/artifacts/tokenizer_ch02.json").read_text(encoding="utf-8"))["merges"]]
TEXTS = [ar("al-'ilm nur."), "Knowledge is light.", "知识是光。", "ज्ञान प्रकाश है।"]


def make_batch(sequences):
    T = max(len(s) for s in sequences) + 1
    x, y, mask = [], [], []
    for s in sequences:
        n_pad = T - (len(s) + 1)
        x.append([BOS] + s + [PAD] * n_pad)
        y.append(s + [EOS] + [IGNORE] * n_pad)
        mask.append([True] * (len(s) + 1) + [False] * n_pad)
    return torch.tensor(x), torch.tensor(y), torch.tensor(mask)


def learn(lr, steps=40):
    """The Section 3.6 experiment. Returns the loss every ten steps, and the BOS row before and after learning."""
    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    torch.manual_seed(2026)
    E = (torch.randn(768, 4) * 0.02).requires_grad_()
    target = torch.tensor([[1.0, 1, 1, 1], [-1, -1, -1, -1], [1, -1, 1, -1], [-1, 1, -1, 1]])
    m = mask.unsqueeze(-1).float()
    losses = []
    for step in range(steps + 1):
        loss = (((E[x] * m).sum(dim=1) / m.sum(dim=1) - target) ** 2).mean()
        if step % 10 == 0:
            losses.append(round(loss.item(), 4))
        loss.backward()
        with torch.no_grad():
            E -= lr * E.grad
        E.grad = None
    return losses, E[BOS].detach()




if __name__ == "__main__":
    x, y, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    print(tuple(x.shape), int(mask.sum()), int((~mask).sum()))
    print(learn(5.0)[0])
