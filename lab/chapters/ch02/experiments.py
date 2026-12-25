"""Chapter 2's experiments. Every number in the text and in the figures comes from here.

    python experiments.py            # prints all the tables (about half a minute)

1. duplicates: what does repetition do to the tokenizer?
2. leakage: how much does leaking from the test set inflate the result?
3. premium: how much does each language cost on a parallel text?
4. project: the project experiment: we choose on validation, and measure on the test set once.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "ch01")]

from mini_bpe import FIRST_MERGE, build_table, decode, merge, to_bytes, train  # noqa: E402
from mini_data import measure, read_jsonl, remove_exact_duplicates, split_by_group  # noqa: E402

CORPUS = LAB / "project/data/ch02/corpus.jsonl"
UDHR = LAB / "data/udhr/udhr.jsonl"
LANGS = ("en", "es", "fr", "ar", "zh", "hi")


def encoder(merges):
    """A fast encoding that applies the rules in their order, and checks the round trip (Chapter 1, Exercise 7)."""
    def encode(text):
        ids = to_bytes(text)
        for rank, pair in enumerate(merges):
            ids = merge(ids, pair, FIRST_MERGE + rank)
        assert decode(ids, merges) == text
        return ids
    return encode


def project_splits():
    return split_by_group(remove_exact_duplicates(read_jsonl(CORPUS)))


def texts(docs, lang=None):
    return [d["text"] for d in docs if lang is None or d["language"] == lang]


# 1 ---------------------------------------------------------------------
def duplicates(copies=20, cap=768):
    s = project_splits()
    clean = texts(s["train"])
    repeated = [texts(s["train"], "ar")[0], texts(s["train"], "en")[0]]
    dirty = clean + repeated * (copies - 1)       # each repeated text became 20 copies
    out = {}
    for name, data in (("clean", clean), ("dirty", dirty)):
        merges = train(data, cap)
        table = build_table(merges)
        # pieces that appear in no other learning text
        rest = "\n".join(t for t in clean if t not in repeated).encode("utf-8")
        pieces = [table[FIRST_MERGE + r] for r in range(len(merges))]
        only_dup = [p for p in pieces if p not in rest]
        whole = sum(1 for t in repeated if t.encode("utf-8") in pieces)
        held = {lang: measure(texts(s["val"], lang), encoder(merges))["tokens"] for lang in ("ar", "en")}
        out[name] = {"merges": len(merges), "only_in_repeated": len(only_dup),
                     "whole_documents": whole, "longest": max(map(len, pieces)), "val_tokens": held}
    return out


# 2 ---------------------------------------------------------------------
def udhr():
    rows = [json.loads(line) for line in UDHR.read_text(encoding="utf-8").splitlines()]
    learn = [r["text"] for r in rows if r["article"] <= 24]
    leak = [r["text"] for r in rows]                       # and with it the held-out articles
    held = {lang: [r["text"] for r in rows if r["lang"] == lang and r["article"] > 24] for lang in LANGS}
    return learn, leak, held


def leakage(n_merges=1000):
    learn, leak, held = udhr()
    out = {}
    for name, data in (("honest", learn), ("leaked", leak)):
        merges = train(data, FIRST_MERGE + n_merges)
        enc = encoder(merges)
        out[name] = {lang: measure(held[lang], enc) for lang in LANGS}
    return out


# 3 ---------------------------------------------------------------------
def premium():
    """The tokens for each language divided by the English tokens, for the same text."""
    _, _, held = udhr()
    project = json.loads((LAB / "project/artifacts/tokenizer_ch02.json").read_text(encoding="utf-8"))
    project_merges = [tuple(p) for p in project["merges"]]
    learn, _, _ = udhr()
    six = train(learn, FIRST_MERGE + 1000)
    out = {}
    for name, merges in (("bytes", []), ("project", project_merges), ("six", six)):
        enc = encoder(merges)
        counts = {lang: measure(held[lang], enc)["tokens"] for lang in LANGS}
        out[name] = {lang: (counts[lang], counts[lang] / counts["en"]) for lang in LANGS}
    return out


# 4 ---------------------------------------------------------------------
def project(caps=(259, 320, 512, 768)):
    s = project_splits()
    val = {}
    chosen = None
    for cap in caps:
        merges = train(texts(s["train"]), cap)
        enc = encoder(merges)
        by_lang = {lang: measure(texts(s["val"], lang), enc) for lang in ("ar", "en")}
        score = sum(m["tokens"] / m["bytes"] for m in by_lang.values()) / 2
        val[cap] = {"actual": FIRST_MERGE + len(merges), "ar": by_lang["ar"]["tokens"],
                    "en": by_lang["en"]["tokens"], "score": score}
        if chosen is None or score < val[chosen]["score"]:
            chosen, chosen_merges = cap, merges
    # the test set once: the chosen tokenizer and the bytes baseline only
    test = {}
    for lang in ("ar", "en"):
        test[lang] = {"selected": measure(texts(s["test"], lang), encoder(chosen_merges)),
                      "bytes": measure(texts(s["test"], lang), encoder([]))}
    return {"val": val, "chosen": chosen, "test": test, "merges": chosen_merges}


if __name__ == "__main__":
    d = duplicates()
    print("duplicates")
    for k, v in d.items():
        print(f"  {k}: merges={v['merges']} only_in_repeated={v['only_in_repeated']} "
              f"whole_documents={v['whole_documents']} longest={v['longest']} val_tokens={v['val_tokens']}")
    lk = leakage()
    print("leakage (bytes per token on held-out articles)")
    for lang in LANGS:
        h, l = lk["honest"][lang], lk["leaked"][lang]
        print(f"  {lang}: honest={h['bytes'] / h['tokens']:.2f} leaked={l['bytes'] / l['tokens']:.2f}")
    pr = premium()
    print("premium (tokens relative to English)")
    for name, row in pr.items():
        print("  " + name + ": " + " ".join(f"{lang}={row[lang][0]}({row[lang][1]:.2f})" for lang in LANGS))
    p = project()
    print("project validation")
    for cap, v in p["val"].items():
        print(f"  cap={cap} actual={v['actual']} ar={v['ar']} en={v['en']} score={v['score']:.6f}")
    print("  chosen", p["chosen"])
    for lang, v in p["test"].items():
        print(f"  test {lang}: {v}")
