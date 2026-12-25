"""Solutions to Chapter 2's exercises that need code: 4, 5, 6, 7 and 8.

    python solutions.py       # from the lab/chapters/ch02 folder (about half a minute)
"""
import json
import unicodedata
from collections import Counter

from experiments import CORPUS, FIRST_MERGE, LANGS, UDHR, build_table, encoder, measure, train, udhr
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group, rank_key


def exercise_4(copies=5):
    """Repetition with five copies: how many rules go to the two documents?"""
    texts = [d["text"] for d in read_jsonl(CORPUS)]
    repeated = [texts[0], texts[-1]]
    merges = train(texts + repeated * (copies - 1), 768)
    pieces = [build_table(merges)[FIRST_MERGE + r] for r in range(len(merges))]
    others = "\n".join(texts[1:-1]).encode("utf-8")
    only = sum(1 for p in pieces if p not in others)
    whole = sum(1 for t in repeated if t.encode("utf-8") in pieces)
    return only, whole


def exercise_5(seed=7):
    splits = split_by_group(remove_exact_duplicates(read_jsonl(CORPUS)), seed=seed)
    return {name: dict(Counter(d["language"] for d in part)) for name, part in splits.items()}


def exercise_6():
    """A tokenizer from English and Arabic alone: the cost of the other languages."""
    rows = [json.loads(line) for line in UDHR.read_text(encoding="utf-8").splitlines()]
    learn = [r["text"] for r in rows if r["article"] <= 24 and r["lang"] in ("en", "ar")]
    enc = encoder(train(learn, FIRST_MERGE + 1000))
    _, _, held = udhr()
    counts = {lang: measure(held[lang], enc)["tokens"] for lang in LANGS}
    return {lang: round(counts[lang] / counts["en"], 2) for lang in LANGS}


def split_report(splits, minimum=5):
    """Exercise 7: we reject a split that has fewer than five documents for any language."""
    languages = {d["language"] for part in splits.values() for d in part}
    for name in ("val", "test"):
        counts = Counter(d["language"] for d in splits[name])
        for lang in sorted(languages):
            if counts[lang] < minimum:
                raise ValueError(f"{name}: {lang} has {counts[lang]} documents, need {minimum}")
    return True


def simple_split(docs):
    """The simple split by remainder from Section 2.5."""
    splits = {"train": [], "val": [], "test": []}
    for d in docs:
        b = int.from_bytes(rank_key(d["group_id"])[:8], "big") % 100
        splits["train" if b < 80 else "val" if b < 90 else "test"].append(d)
    return splits


def exercise_8():
    docs = remove_exact_duplicates(read_jsonl(CORPUS))
    changed = sum(1 for d in docs if unicodedata.normalize("NFC", d["text"]) != d["text"])
    results = []
    for normalize in (False, True):
        texts = {}
        for d in docs:
            texts[d["id"]] = unicodedata.normalize("NFC", d["text"]) if normalize else d["text"]
        splits = split_by_group(docs)
        merges = train([texts[d["id"]] for d in splits["train"]], 768)
        results.append(measure([texts[d["id"]] for d in splits["val"]], encoder(merges))["tokens"])
    return changed, results


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    try:
        split_report(simple_split(read_jsonl(CORPUS)))
    except ValueError as error:
        print("7:", error)
    print("8:", exercise_8())
