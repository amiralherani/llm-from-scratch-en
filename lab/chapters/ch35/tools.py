"""Tool calling from Chapter 35, as written in the text.

    python tools.py       # from the lab/chapters/ch35 folder

Fine-tunes the model to call a calculator, then measures it on the frozen set.
"""
import collections
import re
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch34")]
import harness as H  # noqa: E402

E, S, R, I, C, K, D = H.E, H.S, H.R, H.I, H.C, H.K, H.D
TOOL = C.V_CHAT
ROLES = {"system": C.SYSTEM, "user": C.USER, "assistant": C.ASSISTANT,
         "tool": TOOL}
CALL = re.compile(r"(add|max)\((\d{1,4}),(\d{1,4})\)")
TOOLS = {"add": lambda a, b: a + b, "max": max}
OUT = S.LAB / "data/tools"
EPOCHS, LR = 10, 3e-4


def call_for(r):
    """The call we teach the model for each arithmetic task, or None."""
    nums = R.numbers_in(r["messages"][-2]["content"])
    if r["task"] == "add":
        return f"add({nums[0]},{nums[1]})"
    if r["task"] == "next":
        return f"add({nums[0]},1)"
    if r["task"] == "max":
        return f"max({nums[0]},{nums[1]})"
    return None


def with_tool(r):
    """The same conversation, with the tool call and its result before the answer."""
    call = call_for(r)
    if call is None:
        return r
    name, a, b = parse(call)
    *head, user, answer = r["messages"]
    result = str(TOOLS[name](a, b))
    return dict(r, messages=head + [
        user, {"role": "assistant", "content": call},
        {"role": "tool", "content": result}, answer])


def encode(messages, complete=True):
    """Chapter 24's format plus a tool role; learn assistant replies."""
    ids, learn = [C.BOS], [False]
    for m in messages:
        body = S.ENC(m["content"]) + [C.EOS]
        mine = m["role"] == "assistant"
        ids += [ROLES[m["role"]]] + body
        learn += [False] + [mine] * len(body)
    if not complete:
        ids.append(C.ASSISTANT)
        learn.append(False)
    return ids, learn


def parse(text):
    """(tool name, a, b) if the text is exactly our format, else None."""
    m = CALL.fullmatch(text)
    if m is None:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def allowed(call, question, tools=("add", "max")):
    """Our decision: an allowed tool, numbers from the question or 1."""
    name, a, b = call
    nums = set(R.numbers_in(question)) | {1}
    if name not in tools:
        return False, "tool not allowed"
    if a not in nums or b not in nums:
        return False, "a number not in the question"
    return True, "allowed"


def reply(model, messages, n_new=12):
    """One reply by the top token: the text, whether it stopped, and the number of new tokens."""
    ids, _ = encode(messages, complete=False)
    out, why = K.generate_cached(model, ids, n_new, temperature=0)
    text, ended = D.as_reply(out, why)
    return text, ended, len(ids), len(out)


def agent(model, record, max_calls=1, tools=("add", "max")):
    """Model replies; on a tool request we decide; it replies again."""
    messages = record["messages"][:-1]
    question = messages[-1]["content"]
    calls, steps, seen = [], [], 0
    while True:
        text, ended, prompt, made = reply(model, messages)
        steps.append((prompt, made))
        call = parse(text) if ended else None
        if call is None:
            score, reason = R.verify(record, text, ended)
            state = "direct" if not calls else "after_tool"
            return {"state": state, "score": score, "reason": reason,
                    "text": text, "calls": calls, "steps": steps}
        ok, why = allowed(call, question, tools)
        if not ok or seen == max_calls:
            return {"state": "refused", "score": 0,
                    "reason": why if not ok else "too many calls",
                    "text": text, "calls": calls + [call],
                    "steps": steps}
        seen += 1
        result = str(TOOLS[call[0]](call[1], call[2]))
        calls.append(call)
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "tool", "content": result}]


def train(out=OUT, epochs=EPOCHS, lr=LR, seed=2026):
    """From Chapter 25's weights: a new role for the tool, then fine-tuning on the conversations."""
    splits = I.build()
    model = C.add_tokens(S.load_sft(), 1)
    data = {k: [encode(with_tool(r)["messages"]) for r in splits[k]]
            for k in ("train", "val")}
    return S.finetune(model, data["train"], data["val"],
                      epochs=epochs, lr=lr, seed=seed, out=out)


def load(path=OUT / "best.pt"):
    """The model fine-tuned on tools, with 2052 tokens."""
    model = C.add_tokens(S.load_sft(), 1)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def measure(model, records, **kw):
    """For each question: the loop's result, with its task, language and group."""
    rows = {}
    for r in records:
        row = agent(model, r, **kw)
        row.update(task=r["task"], lang=r["lang"], group=r["group"],
                   greedy=row["score"])
        rows[E.key_of(r)] = row
    return rows


def summary(rows):
    """The count of each case, and the number right in each task."""
    states = collections.Counter(x["state"] for x in rows.values())
    tasks = collections.Counter()
    for x in rows.values():
        tasks[x["task"]] += x["score"]
    return dict(states), dict(tasks)


def host_answer(record, row):
    """If the program returned the tool's result as the answer, instead of the model writing it."""
    if row["state"] == "after_tool":
        name, a, b = row["calls"][0]
        return R.verify(record, str(TOOLS[name](a, b)), True)[0]
    return row["score"]


def diagnose(record, row):
    """Where the loop went wrong on an arithmetic question, or None for a non-arithmetic one."""
    want = call_for(record)
    if want is None:
        return None
    if not row["calls"]:
        return "no call"
    got = row["calls"][0]
    if row["state"] == "refused":
        return "call refused"
    if got[0] != parse(want)[0]:
        return "another tool"
    if got != parse(want):
        return "other numbers"
    return "right" if row["score"] else "right call, wrong answer"


if __name__ == "__main__":
    if not (OUT / "best.pt").exists():
        train()
    model = load()
    rows = measure(model, H.load_heldout())
    print(summary(rows), sum(x["score"] for x in rows.values()))
