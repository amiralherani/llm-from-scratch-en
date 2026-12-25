"""GRPO from Chapter 28, as written in the text.

    python grpo.py       # from the lab/chapters/ch28 folder

Trains the fine-tuned model with the verifier's reward, and saves to lab/data/grpo.
"""
import copy
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch26"), str(CH / "ch27")]
import reward as R  # noqa: E402

S, C, I = R.S, R.C, R.I
K, TEMP, N_NEW = 8, 1.0, 12
PROMPTS, STEPS, LR, WARMUP = 16, 300, 1e-4, 10
EPS, BETA, INNER = 0.2, 0.04, 2
OUT = S.LAB / "data/grpo"


def frozen(model):
    """A copy that never changes and takes no gradient."""
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def rollout(model, record, g, k=K, temperature=TEMP, n_new=N_NEW):
    """k replies to one question at once: tokens, and stopped or not."""
    prompt, _ = C.encode_chat(record["messages"][:-1], S.ENC,
                              complete=False)
    seqs = torch.tensor([prompt] * k)
    done = torch.zeros(k, dtype=torch.bool)
    outs = [[] for _ in range(k)]
    with torch.no_grad():
        for _ in range(n_new):
            scores = model(seqs)[:, -1].double()
            scores[:, [C.PAD, C.BOS]] = -math.inf
            p = torch.softmax(scores / temperature, dim=-1)
            nxt = torch.multinomial(p, 1, generator=g).squeeze(1)
            for i in range(k):
                if not done[i]:
                    outs[i].append(nxt[i].item())
            done |= nxt == C.EOS
            if done.all():
                break
            seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)
    return prompt, outs


def score(record, out):
    """The verifier's reward for one reply, from its tokens."""
    ended = bool(out) and out[-1] == C.EOS
    body = out[:-1] if ended else out
    text = C.decode_text(body, S.MERGES)
    return R.verify(record, text, ended)[0]


def advantages(rewards, delta=1e-6):
    """Each reward minus the group mean, divided by its deviation."""
    m = sum(rewards) / len(rewards)
    s = R.spread(rewards)
    if s == 0:
        return [0.0] * len(rewards)
    return [(r - m) / (s + delta) for r in rewards]


def batch_of(groups):
    """All replies as one batch: input, target token, and mask."""
    rows = [(prompt, out) for prompt, outs, _ in groups for out in outs]
    width = max(len(p) + len(o) for p, o in rows) - 1
    x = torch.full((len(rows), width), C.PAD)
    y = torch.full((len(rows), width), C.IGNORE)
    for i, (p, o) in enumerate(rows):
        seq = p + o
        x[i, :len(seq) - 1] = torch.tensor(seq[:-1])
        y[i, len(p) - 1:len(seq) - 1] = torch.tensor(o)
    return x, y


def token_logp(model, x, y):
    """Log prob of each reply token, on the support we sampled from."""
    scores = model(x).double()
    scores[..., [C.PAD, C.BOS]] = -math.inf
    logp = F.log_softmax(scores, dim=-1)
    picked = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return torch.where(y != C.IGNORE, picked, 0.0)


def grpo_loss(policy, x, y, adv, old, ref, eps=EPS, beta=BETA):
    """GRPO loss: mean over each reply's tokens, then over replies."""
    keep = (y != C.IGNORE).double()
    new = token_logp(policy, x, y)
    ratio = torch.exp(new - old)
    a = adv.unsqueeze(1)
    surr = torch.min(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)
    d = ref - new
    kl = torch.expm1(d) - d
    per = ((surr - beta * kl) * keep).sum(1) / keep.sum(1)
    clipped = ((ratio - 1).abs() > eps).double() * keep
    stats = {"kl": ((kl * keep).sum() / keep.sum()).item(),
             "clipped": (clipped.sum() / keep.sum()).item()}
    return -per.mean(), stats


def step_once(policy, ref, opt, records, g, inner=INNER):
    """One step: sample, reward, then update on mixed groups."""
    policy.eval()
    groups, rewards = [], []
    for r in records:
        prompt, outs = rollout(policy, r, g)
        rs = [score(r, o) for o in outs]
        rewards += rs
        if 0 < sum(rs) < len(rs):
            groups.append((prompt, outs, advantages(rs)))
    row = {"reward": sum(rewards) / len(rewards),
           "mixed": len(groups) / len(records)}
    if not groups:
        return row
    x, y = batch_of(groups)
    adv = torch.tensor([a for *_, advs in groups for a in advs],
                       dtype=torch.float64)
    with torch.no_grad():
        old = token_logp(policy, x, y)
        base = token_logp(ref, x, y)
    policy.train()
    for _ in range(inner):
        loss, stats = grpo_loss(policy, x, y, adv, old, base)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    row.update(stats)
    return row


def evaluate(model, split="val"):
    """Top-token match per task: (correct, total)."""
    table = {}
    for r in I.build()[split]:
        text, ended = S.answer(model, r["messages"][:-1])
        right, total = table.get(r["task"], (0, 0))
        table[r["task"]] = (right + R.verify(r, text, ended)[0],
                            total + 1)
    return table


def train_grpo(policy, records, steps=STEPS, lr=LR, seed=2026,
               every=50, out=None):
    """GRPO from the fine-tuned weights, with a record of each step and an evaluation every every steps."""
    ref = frozen(policy)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    order = random.Random(seed)
    opt = S.AdamW(policy.parameters(), lr=lr)
    pool, history = [], []
    for step in range(1, steps + 1):
        if len(pool) < PROMPTS:
            more = list(records)
            order.shuffle(more)
            pool += more
        batch, pool = pool[:PROMPTS], pool[PROMPTS:]
        opt.lr = S.lr_at(step, steps, WARMUP, lr, lr / 10)
        row = {"step": step, **step_once(policy, ref, opt, batch, g)}
        if step % every == 0:
            policy.eval()
            row["val"] = evaluate(policy, "val")
            row["web"] = S.web_loss(policy)
        history.append(row)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), out / "last.pt")
        text = json.dumps(history, ensure_ascii=False)
        (out / "history.json").write_text(text, encoding="utf-8")
    return history


def load_grpo(path=OUT / "last.pt"):
    model = S.base()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


if __name__ == "__main__":
    splits = I.build()
    model = S.load_sft()
    hist = train_grpo(model, splits["train"], out=OUT)
    for row in hist:
        if "val" in row:
            print(row["step"], round(row["reward"], 3), row["val"])
