"""The instruction data from Chapter 24, as written in the text.

    python instructions.py     # from the lab/chapters/ch24 folder: writes the splits to lab/data/instructions

Two kinds of conversation: forty that the author wrote by hand in the first edition, and conversations
that we generate by rules, each with one right answer that we can check.
"""
import collections
import hashlib
import json
import sys
from pathlib import Path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

CH = Path(__file__).resolve().parents[1]
LAB = CH.parent
OUT = LAB / "data/instructions"
ORIGINAL = LAB / "project/data/ch24"
LICENSE = ar("license_ch24")

WORDS = [
    (ar("shams"), "sun"), (ar("qamar"), "moon"), (ar("ma'"), "water"), (ar("kitab"), "book"),
    (ar("bayt"), "house"), (ar("bab"), "door"), (ar("shajara"), "tree"), (ar("bahr"), "sea"),
    (ar("qitta"), "cat"), (ar("kalb"), "dog"), (ar("ta'ir"), "bird"), (ar("samaka"), "fish"),
    (ar("halib"), "milk"), (ar("khubz"), "bread"), (ar("tuffaha"), "apple"), (ar("sayyara"), "car"),
    (ar("tariq"), "road"), (ar("madina"), "city"), (ar("madrasa"), "school"),
    (ar("mu'allim"), "teacher"), (ar("talib"), "student"), (ar("qalam"), "pen"),
    (ar("waraqa"), "paper"), (ar("tawila"), "table"), (ar("kursi"), "chair"),
    (ar("nafidha"), "window"), (ar("nahr"), "river"), (ar("jabal"), "mountain"),
    (ar("najma"), "star"), (ar("sama'"), "sky"), (ar("matar"), "rain"), (ar("rih"), "wind"),
    (ar("nar"), "fire"), (ar("dhahab"), "gold"), (ar("hadid"), "iron"), (ar("milh"), "salt"),
    (ar("sukkar"), "sugar"), (ar("qahwa"), "coffee"), (ar("shay"), "tea"),
    (ar("sadiq"), "friend"), (ar("umm"), "mother"), (ar("ab"), "father"),
    (ar("akh"), "brother"), (ar("ukht"), "sister"), (ar("tifl"), "child"), (ar("yad"), "hand"),
    (ar("'ayn"), "eye"), (ar("ra's"), "head"), (ar("qalb"), "heart"), (ar("yawm"), "day"),
    (ar("layl"), "night"), (ar("sabah"), "morning"), (ar("sana"), "year"),
    (ar("usbu'"), "week"), (ar("hadiqa"), "garden"), (ar("zahra"), "flower"),
    (ar("hisan"), "horse"), (ar("jamal"), "camel"), (ar("safina"), "ship"),
    (ar("suq"), "market"),
]

PROMPTS = {
    "add": (ar("kam yusawi {a} + {b}?"), "What is {a} + {b}?"),
    "next": (ar("ma al-'adad alladhi ya'ti ba'd {a}?"), "What number comes after {a}?"),
    "max": (ar("ayyuhuma akbar: {a} am {b}?"), "Which is larger: {a} or {b}?"),
    "copy": (ar("uktub hadhihi al-kalima kama hiya: {w}"), "Repeat this word exactly: {w}"),
    "translate": (ar("tarjim ila al-injliziya: {w}"), "Translate into Arabic: {w}"),
}
SYSTEM = (ar("ajib bi-raqm faqat."), "Reply with a number only.")


def chat(user, answer, system=None):
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": user},
                       {"role": "assistant", "content": answer}]


def record(task, group, lang, messages):
    return {"id": f"{group}-{lang}", "group": group, "task": task,
            "lang": lang, "messages": messages,
            "source": "generated-ch24", "license": LICENSE}


def generated():
    """Each problem in both languages, in one group."""
    out = []
    for a in range(10):
        for b in range(a, 10):
            group = f"add-{a}-{b}"
            for x, y in {(a, b), (b, a)}:
                for k, lang in enumerate(("ar", "en")):
                    system = SYSTEM[k] if (a + b) % 2 else None
                    q = PROMPTS["add"][k].format(a=x, b=y)
                    out.append(record("add", group, lang,
                                      chat(q, str(x + y), system)))
    for a in range(99):
        for k, lang in enumerate(("ar", "en")):
            q = PROMPTS["next"][k].format(a=a)
            out.append(record("next", f"next-{a}", lang, chat(q, str(a + 1))))
    for a in range(15):
        for b in range(a + 1, 15):
            for x, y in ((a, b), (b, a)):
                for k, lang in enumerate(("ar", "en")):
                    q = PROMPTS["max"][k].format(a=x, b=y)
                    out.append(record("max", f"max-{a}-{b}", lang,
                                      chat(q, str(b))))
    for ar, en in WORDS:
        group = f"word-{en}"
        for k, (lang, w) in enumerate((("ar", ar), ("en", en))):
            q = PROMPTS["copy"][k].format(w=w)
            out.append(record("copy", group, lang, chat(q, w)))
            q = PROMPTS["translate"][k].format(w=w)
            other = en if lang == "ar" else ar
            out.append(record("translate", group, lang, chat(q, other)))
    return out


def original():
    """The forty from the first edition, in our record format."""
    out = []
    for split in ("train", "val", "test"):
        path = ORIGINAL / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.append({"id": r["id"], "group": r["group_id"],
                        "task": "authored", "lang": r["language"],
                        "messages": r["messages"],
                        "source": "authored-ch24", "license": LICENSE})
    return out


def split_of(group):
    """The split from the group's hash: the two counterparts in the two languages are always in the same split."""
    r = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
    return {0: "val", 1: "test"}.get(r, "train")


def build():
    splits = collections.defaultdict(list)
    for r in original() + generated():
        splits[split_of(r["group"])].append(r)
    return dict(splits)


def write(splits, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(name, out=OUT):
    with open(out / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    splits = build()
    write(splits)
    for name in ("train", "val", "test"):
        print(name, len(splits[name]))
    sys.exit(0)
