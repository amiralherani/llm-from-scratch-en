"""Training the first language transformer, from Chapter 11, as written in the text.

    python training.py        # from the lab/chapters/ch11 folder
"""
import copy
import math
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch10")]
from transformer import ClassicalLM, bigram  # noqa: E402
sys.path[:0] = [str(CH / "ch02")]
from bigram import BOS, EOS, PAD, MERGES, encode, show  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def init_small(model, std=0.02):
    """Each matrix from a normal distribution with deviation 0.02, as in GPT-2."""
    for p in model.parameters():
        if p.dim() == 2:
            torch.nn.init.normal_(p, mean=0.0, std=std)
    return model


def fit(model, data, epochs=30, lr=3e-3, patience=None, clip=1.0):
    """Trains, measures after each epoch, and keeps the best state on validation.

    Returns (history, best_epoch, clipped) and leaves the best state in the model.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.eval()
    history = [(0, bigram.evaluate(model, data["train"]),
                bigram.evaluate(model, data["val"]))]
    best_val, best_epoch = history[0][2], 0
    best_state = copy.deepcopy(model.state_dict())
    clipped, steps = 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, mask in bigram.batches(data["train"], seed=2026 + epoch):
            s, n = bigram.nll(model(x, mask), y)
            opt.zero_grad()
            (s / n).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            clipped += int(norm > clip)
            steps += 1
            opt.step()
        model.eval()
        train_loss = bigram.evaluate(model, data["train"])
        val_loss = bigram.evaluate(model, data["val"])
        history.append((epoch, train_loss, val_loss))
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif patience is not None and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return history, best_epoch, clipped / steps


@torch.no_grad()
def generate(model, ids, n_new, temperature=1.0, top_k=None, seed=2026):
    """Adds token after token, and stops at EOS or at the context limit."""
    g = torch.Generator().manual_seed(seed)
    ids = list(ids)
    T_max = model.pos.num_embeddings
    for _ in range(n_new):
        if len(ids) == T_max:
            break
        scores = model(torch.tensor([ids]))[0, -1].double()
        scores[[PAD, BOS]] = -math.inf
        if temperature == 0:
            nxt = scores.argmax().item()
        else:
            scores = scores / temperature
            if top_k is not None:
                kth = scores.topk(top_k).values[-1]
                scores[scores < kth] = -math.inf
            p = torch.softmax(scores, dim=0)
            nxt = torch.multinomial(p, 1, generator=g).item()
        ids.append(nxt)
        if nxt == EOS:
            break
    return ids


def data_size_experiment(fractions=(0.25, 0.5, 1.0), seed=7):
    """Section 11.6: the best validation loss with a part of the training texts."""
    import random
    data = bigram.load_data()
    docs = list(data["train"])
    random.Random(seed).shuffle(docs)
    result = {}
    for frac in fractions:
        part = {"train": docs[:round(len(docs) * frac)], "val": data["val"]}
        torch.manual_seed(2026)
        model = init_small(ClassicalLM())
        history, best, _ = fit(model, part, epochs=40, patience=3)
        result[frac] = (len(part["train"]), history[best][2])
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = bigram.load_data()
    torch.manual_seed(2026)
    model = init_small(ClassicalLM())
    history, best, clipped = fit(model, data, patience=3)
    for epoch, tr, va in history:
        print(f"{epoch:2d}  {tr:.3f}  {va:.3f}")
    print("best", best, round(math.exp(history[best][2]), 1), round(clipped, 2))
    prompt = [BOS] + encode(ar("al-dhaka' al-istina'i"), MERGES)
    print(show(generate(model, prompt, 24, temperature=0)))
    print(show(generate(model, prompt, 24, temperature=0.8, top_k=30)))
    print(data_size_experiment())
