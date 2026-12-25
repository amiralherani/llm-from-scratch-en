"""A small BPE tokenizer: the code that Chapter 1 builds step by step.

It needs no outside library. The hardened version, with input checks and saving,
is in project/src/arabic_llm/tokenizer.py and gives the same results.
"""
from collections import Counter

PAD, BOS, EOS = 256, 257, 258   # special tokens that stand for no text
FIRST_MERGE = 259               # the first ID the tokenizer learns


def to_bytes(text):
    return list(text.encode("utf-8"))


def count_pairs(docs):
    counts = Counter()
    for ids in docs:                    # each document on its own
        counts.update(zip(ids, ids[1:]))
    return counts


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i:i + 2]) == pair:
            out.append(new_id)
            i += 2                      # we used up two items
        else:
            out.append(ids[i])
            i += 1
    return out


def train(texts, vocab_size, min_frequency=2):
    docs = [to_bytes(text) for text in texts]
    merges = []
    while FIRST_MERGE + len(merges) < vocab_size:
        counts = count_pairs(docs)
        if not counts:
            break
        # the most frequent first; on a tie, the numerically smallest pair
        best = min(counts, key=lambda p: (-counts[p], p))
        if counts[best] < min_frequency:
            break
        new_id = FIRST_MERGE + len(merges)
        docs = [merge(ids, best, new_id) for ids in docs]
        merges.append(best)
    return merges


def encode(text, merges):
    ids = to_bytes(text)
    rank = {pair: r for r, pair in enumerate(merges)}
    while True:
        known = [p for p in zip(ids, ids[1:]) if p in rank]
        if not known:
            return ids
        first = min(known, key=rank.get)   # the rule learned earliest
        ids = merge(ids, first, FIRST_MERGE + rank[first])


def build_table(merges):
    table = {i: bytes([i]) for i in range(256)}
    for r, (a, b) in enumerate(merges):
        table[FIRST_MERGE + r] = table[a] + table[b]
    return table


def decode(ids, merges):
    table = build_table(merges)
    data = b"".join(table[i] for i in ids if i not in (PAD, BOS, EOS))
    return data.decode("utf-8")
