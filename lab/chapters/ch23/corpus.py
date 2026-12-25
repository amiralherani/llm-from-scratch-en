"""Downloading the larger corpus from Chapter 23, as written in the text.

    python corpus.py        # from the lab/chapters/ch23 folder: downloads, cleans and tokenizes

The download needs only Python's standard library: about 60 megabytes become
about 15 megabytes of text in lab/data/web. Then we learn a new tokenizer
and write the tokens to lab/data/web_tokens.
"""
import collections
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch01")]
from mini_bpe import BOS, EOS, FIRST_MERGE, encode, merge  # noqa: E402

LAB = Path(__file__).resolve().parents[2]
WEB = LAB / "data/web"
TOKENS = LAB / "data/web_tokens"
API = "https://datasets-server.huggingface.co/rows"

SOURCES = {
    "ar": ("epfml/FineWeb2-HQ", "arb_Arab"),
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
}
PAGES = {"ar": 12, "en": 13}     # each page is a hundred documents


def page(lang, offset, length=100, tries=5):
    dataset, config = SOURCES[lang]
    query = urllib.parse.urlencode({
        "dataset": dataset, "config": config, "split": "train",
        "offset": offset, "length": length})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{API}?{query}",
                                        timeout=120) as reply:
                rows = json.load(reply)["rows"]
            return [{"id": r["row"]["id"], "url": r["row"]["url"],
                     "text": r["row"]["text"]} for r in rows]
        except (urllib.error.URLError, TimeoutError) as error:
            wait = 2 ** attempt
            print(f"  attempt {attempt + 1} failed ({error}); waiting {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"could not download {lang} from offset {offset}")


def fetch(lang, pages=None, out=WEB):
    """Downloads pages in order; resumes if cut off."""
    pages = PAGES[lang] if pages is None else pages
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{lang}.jsonl"
    done = 0
    if path.exists():
        done = sum(1 for _ in path.open(encoding="utf-8"))
    with path.open("a", encoding="utf-8") as f:
        for offset in range(done, pages * 100, 100):
            for doc in page(lang, offset):
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {lang}: {offset + 100} documents")
            time.sleep(0.5)
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


EXPECTED = {"ar": "00a8b599d195479c", "en": "6855ccb28acb61ea"}


def digest(lang, out=WEB):
    """The fingerprint of the lines we use from the file, to compare with the book's fingerprint."""
    h = hashlib.sha256()
    with (out / f"{lang}.jsonl").open("rb") as f:
        for _, line in zip(range(PAGES[lang] * 100), f):
            h.update(line)
    return h.hexdigest()[:16]


def load(lang, out=WEB):
    with (out / f"{lang}.jsonl").open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    return docs[:PAGES[lang] * 100]


LETTERS = {"ar": r"[\u0621-\u064A]", "en": r"[A-Za-z]"}


def script_ratio(text, lang):
    """The share of the wanted language's letters among all letters."""
    letters = re.findall(r"[^\W\d_]", text)
    return len(re.findall(LETTERS[lang], text)) / max(1, len(letters))


def common_lines(texts, min_docs=5):
    """Lines that repeat in five documents or more: lists, sites and copyright notices."""
    seen = collections.Counter(
        line.strip() for t in texts for line in set(t.splitlines())
        if line.strip())
    return {line for line, n in seen.items() if n >= min_docs}


def cut(text, limit=20_000):
    """Cut a long document at the last line before the limit."""
    if len(text) <= limit:
        return text
    return text[:text.rfind("\n", 0, limit) + 1 or limit]


def clean(docs, lang):
    """Returns kept documents, and rejections per reason."""
    boiler = common_lines([d["text"] for d in docs])
    kept, dropped, seen = [], collections.Counter(), set()
    for doc in docs:
        text = doc["text"]
        if script_ratio(text, lang) < 0.7:
            dropped["other language"] += 1
            continue
        lines = [ln for ln in text.splitlines() if ln.strip() not in boiler]
        text = cut(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
        key = hashlib.sha256(text.encode("utf-8")).digest()
        if len(text) < 200:
            dropped["short"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append({"id": doc["id"], "text": text})
    return kept, dropped


def split_of(doc_id):
    """Split from the id's hash: fixed in any order."""
    r = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % 40
    return {0: "val", 1: "test"}.get(r, "train")


def pieces(text):
    """Pieces no merge crosses: [space]word, or one symbol."""
    return re.findall(r" ?\w+|[^\w]", text)


def train_tokenizer(texts, vocab_size):
    """BPE from Chapter 1, but on the distinct pieces with the count of each."""
    words = collections.Counter(p for t in texts for p in pieces(t))
    words = {tuple(w.encode("utf-8")): n for w, n in words.items()}
    merges = []
    while FIRST_MERGE + len(merges) < vocab_size:
        counts = collections.Counter()
        for w, n in words.items():
            for pair in zip(w, w[1:]):
                counts[pair] += n
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        new_id = FIRST_MERGE + len(merges)
        words = {tuple(merge(list(w), best, new_id)) if best[0] in w
                 else w: n for w, n in words.items()}
        merges.append(best)
    return merges


class Encoder:
    """Tokenizes each piece once, and remembers the result."""

    def __init__(self, merges):
        self.merges, self.cache = merges, {}

    def __call__(self, text):
        out = []
        for p in pieces(text):
            if p not in self.cache:
                self.cache[p] = encode(p, self.merges)
            out += self.cache[p]
        return out


def sample(docs, n_bytes):
    """The first documents of the split until their total reaches n_bytes."""
    out, total = [], 0
    for d in docs:
        if total >= n_bytes:
            break
        out.append(d["text"])
        total += len(d["text"].encode("utf-8"))
    return out


def prepare(vocab_size=2048, out=TOKENS):
    """Cleans, learns the tokenizer and writes the token files, and returns what happened."""
    out.mkdir(parents=True, exist_ok=True)
    kept, report = {}, {}
    for lang in SOURCES:
        kept[lang], dropped = clean(load(lang), lang)
        report[lang] = {"docs": len(kept[lang]), "dropped": dict(dropped)}
    train_text = [t for lang in SOURCES for t in sample(
        [d for d in kept[lang] if split_of(d["id"]) == "train"], 1_000_000)]
    merges = train_tokenizer(train_text, vocab_size)
    (out / "merges.json").write_text(json.dumps(merges))
    enc = Encoder(merges)
    files = {}
    for lang in SOURCES:
        for doc in kept[lang]:
            split = split_of(doc["id"])
            name = "train" if split == "train" else f"{lang}_{split}"
            if name not in files:
                files[name] = open(out / f"{name}.bin", "wb")
            ids = [BOS] + enc(doc["text"]) + [EOS]
            np.array(ids, dtype=np.uint16).tofile(files[name])
            report[lang][split] = report[lang].get(split, 0) + len(ids)
    for f in files.values():
        f.close()
    return report


def chars_per_token(texts, encode_fn):
    """How many characters one token carries on average: the more, the longer the context."""
    return sum(len(t) for t in texts) / sum(len(encode_fn(t)) for t in texts)


def load_merges(out=TOKENS):
    return [tuple(p) for p in json.loads((out / "merges.json").read_text())]


def read(name, out=TOKENS):
    return np.memmap(out / f"{name}.bin", dtype=np.uint16, mode="r")


def run():
    for lang in SOURCES:
        fetch(lang)
        same = digest(lang) == EXPECTED[lang]
        print(lang, "the fingerprint matches the book" if same else
              "warning: the texts differ from the book's texts")
    report = prepare()
    for lang, r in report.items():
        print(lang, r)
    print("merges", sha256(TOKENS / "merges.json")[:16])


if __name__ == "__main__":
    sys.exit(run())
