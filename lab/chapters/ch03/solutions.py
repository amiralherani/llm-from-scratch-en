"""Solutions to Chapter 3's exercises that need code: 3, 5, 6, 7 and 8.

    python solutions.py        # from the lab/chapters/ch03 folder (seconds)
"""
import torch

from mini_batch import LAB, MERGES, TEXTS, encode, learn, make_batch
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group


def exercise_5():
    E = torch.arange(15.0).reshape(5, 3).requires_grad_()
    E[torch.tensor([3, 3, 3, 4])].sum().backward()
    return E.grad[3].tolist()


def exercise_6():
    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS[:3]])
    return tuple(x.shape), int((~mask).sum()), mask.numel()


def exercise_7(size=4):
    docs = split_by_group(remove_exact_duplicates(read_jsonl(LAB / "project/data/ch02/corpus.jsonl")))
    lengths = [len(encode(d["text"], MERGES)) + 1 for d in docs["train"]]

    def padding(ls):
        return sum(max(ls[i:i + size]) * len(ls[i:i + size]) - sum(ls[i:i + size])
                   for i in range(0, len(ls), size))
    return padding(lengths), padding(sorted(lengths))


if __name__ == "__main__":
    print("3:", learn(5.0)[1].tolist())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    for lr in (5.0, 20.0, 200.0):
        print("8:", lr, learn(lr)[0])
