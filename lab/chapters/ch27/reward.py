"""Verifiable rewards from Chapter 27, as written in the text.

    python reward.py     # from the lab/chapters/ch27 folder

Measures the learning signal on the training and validation questions.

The verifier reads the model's reply as text, and gives it 1 or 0. It runs nothing from the reply,
reads no file, and contacts no one.
"""
import collections
import math
import re
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch26"), str(CH / "ch27")]
import sft as S  # noqa: E402
from dpo import sample  # noqa: E402

C, I = S.C, S.I
DIGITS = str.maketrans("".join(map(chr, [*range(0x660, 0x66A), *range(0x6F0, 0x6FA)])),
                       "01234567890123456789")
INTEGER = re.compile(r"0|[1-9][0-9]{0,3}")
MAX_CHARS = 32


def as_integer(text):
    """The integer in the reply, or None if it is not a number alone."""
    text = text.translate(DIGITS)
    if INTEGER.fullmatch(text):
        return int(text)
    return None


def numbers_in(question):
    """The numbers written in the question, in order."""
    found = re.findall(r"\d+", question.translate(DIGITS))
    return [int(n) for n in found]


def expected(record):
    """The correct answer computed from the question, not the data."""
    q = record["messages"][-2]["content"]
    task, nums = record["task"], numbers_in(q)
    if task == "add":
        return nums[0] + nums[1]
    if task == "next":
        return nums[0] + 1
    if task == "max":
        return max(nums)
    return record["messages"][-1]["content"]


def verify(record, text, ended):
    """1 if correct and written as asked, else 0, with the reason."""
    if not ended:
        return 0, "did not stop"
    if len(text) > MAX_CHARS or "\ufffd" in text:
        return 0, "format"
    want = expected(record)
    if isinstance(want, int):
        got = as_integer(text)
        if got is None:
            return 0, "format"
        return (1, "right") if got == want else (0, "wrong")
    return (1, "right") if text == want else (0, "wrong")


def naive(record, text, ended):
    """A naive reward: does the answer appear anywhere in the reply?"""
    return int(str(expected(record)) in text)


def group(model, record, k=8, temperature=1.0, seed=0, n_new=12):
    """k sampled replies to one question, and each one's reward."""
    g = torch.Generator().manual_seed(seed)
    prompt = record["messages"][:-1]
    out = []
    for _ in range(k):
        text = sample(model, prompt, temperature, g, n_new)
        ended = text is not None
        out.append(verify(record, text or "", ended)[0])
    return out


def signal(model, records, k=8, temperature=1.0, seed=2026):
    """Per task: mean reward, pass@k, and the share of mixed groups."""
    stats = collections.defaultdict(lambda: [0, 0, 0, 0])
    for i, r in enumerate(records):
        rewards = group(model, r, k, temperature, seed + i)
        s = stats[r["task"]]
        s[0] += sum(rewards)
        s[1] += any(rewards)
        s[2] += 0 < sum(rewards) < k
        s[3] += 1
    return {t: (round(a / (n * k), 3), round(b / n, 3),
                round(c / n, 3), n)
            for t, (a, b, c, n) in stats.items()}


def spread(rewards):
    """The std of the group's rewards: zero when all are equal."""
    m = sum(rewards) / len(rewards)
    return math.sqrt(sum((r - m) ** 2 for r in rewards) / len(rewards))


if __name__ == "__main__":
    splits = I.build()
    model = S.load_sft()
    for name in ("train", "val"):
        print(name, signal(model, splits[name]))
