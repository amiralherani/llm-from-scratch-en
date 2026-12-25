"""Solutions to Chapter 35's exercises that need running.

    python solutions.py       # from the lab/chapters/ch35 folder

The numbers differ from one machine to another, because each machine trained its own models.
"""
import re

import tools as T

H, E, S, R, I, C, K, D = T.H, T.E, T.S, T.R, T.I, T.C, T.K, T.D
if not (T.OUT / "best.pt").exists():
    T.train()
MODEL = T.load()
SPLITS = I.build()
HELDOUT = H.load_heldout()


def total(rows):
    return sum(x["score"] for x in rows.values())


def exercise_4():
    keep_call, keep_tools = T.CALL, dict(T.TOOLS)
    T.CALL = re.compile(r"(add|max|sub)\((\d{1,4}),(\d{1,4})\)")
    T.TOOLS["sub"] = lambda a, b: a - b
    try:
        rows = T.measure(MODEL, HELDOUT)
        subs = sum(any(c[0] == "sub" for c in x["calls"])
                   for x in rows.values())
        print("Exercise 4:", total(rows), subs)
    finally:
        T.CALL, T.TOOLS = keep_call, keep_tools


def exercise_5():
    for name, records in (("old", SPLITS["test"]), ("new", HELDOUT)):
        rows = T.measure(MODEL, records, max_calls=0)
        direct = sum(x["score"] for x in rows.values()
                     if x["state"] == "direct")
        print("Exercise 5:", name, total(rows), direct)


def exercise_6():
    keep = T.allowed

    def tools_only(call, question, tools=("add", "max")):
        return (call[0] in tools, "the allowlist alone")

    T.allowed = tools_only
    parts = (("old", SPLITS["test"]), ("new", HELDOUT))
    try:
        for name, records in parts:
            rows = T.measure(MODEL, records)
            wrong = sum(1 for x in rows.values()
                        if x["state"] == "after_tool"
                        and not x["score"])
            print("Exercise 6:", name, total(rows), wrong)
    finally:
        T.allowed = keep


def spaced(record):
    """A space between a letter and a number written together, in the question alone."""
    *head, user, answer = record["messages"]
    text = re.sub(r"(?<=[^\W\d_])(?=\d)", " ", user["content"])
    return dict(record, messages=head + [dict(user, content=text),
                                         answer])


def exercise_7():
    print("Exercise 7:", spaced(HELDOUT[0])["messages"][0]["content"])
    for name, records in (("old", SPLITS["test"]), ("new", HELDOUT)):
        before = total(T.measure(MODEL, records))
        after = total(T.measure(MODEL, [spaced(r) for r in records]))
        print("Exercise 7:", name, before, after)


def call_only(r):
    """The conversation with the call alone as the answer: no result and no second reply."""
    call = T.call_for(r)
    if call is None:
        return r
    *head, user, _ = r["messages"]
    return dict(r, messages=head + [
        user, {"role": "assistant", "content": call}])


def exercise_8():
    model = C.add_tokens(S.load_sft(), 1)
    data = {k: [T.encode(call_only(r)["messages"]) for r in SPLITS[k]]
            for k in ("train", "val")}
    out = T.OUT / "call_only"
    S.finetune(model, data["train"], data["val"], epochs=T.EPOCHS,
               lr=T.LR, out=out)
    model = T.load(out / "best.pt")
    for name, records in (("old", SPLITS["test"]), ("new", HELDOUT)):
        right = steps = 0
        for r in records:
            asked = r["messages"][:-1]
            text, ended, prompt, made = T.reply(model, asked)
            steps += prompt + made
            call = T.parse(text) if ended else None
            if call is not None:
                q = r["messages"][-2]["content"]
                if T.allowed(call, q)[0]:
                    text = str(T.TOOLS[call[0]](call[1], call[2]))
                else:
                    continue
            right += R.verify(r, text, ended)[0]
        print("Exercise 8:", name, right, round(steps / len(records), 1))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
