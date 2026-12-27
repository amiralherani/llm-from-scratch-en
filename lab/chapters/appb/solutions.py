"""Solutions to the exercises of Appendix B.

    python solutions.py          # from lab/chapters/appb
    python solutions.py 7 8      # chosen exercises

Needs the Qwen3-0.6B weights in data/qwen3-0.6b (Section B.1). Exercises 4 and 5
need the transformers and tokenizers libraries, and skip themselves if they are not
installed. Exercise 6 measures the whole web test again: minutes.
"""
import sys
import time

import torch
import torch.nn.functional as F

import open_model as Q
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

P = Q.P


def chat_ids(tok):
    return torch.tensor([tok.encode(Q.chat(ar("ma 'asimat faransa?")) + ar("'asimat faransa hiya baris."))])


def exercise_4():
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        print("Exercise 4: skipped, the transformers library is not installed")
        return
    ref = AutoModelForCausalLM.from_pretrained(str(Q.HERE), torch_dtype=torch.float32).eval()
    model, tok = Q.load(), Q.QwenTokenizer()
    x = chat_ids(tok)
    with torch.no_grad():
        a, b = model(x), ref(x).logits
    print("Exercise 4:", f"{(a - b).abs().max().item():.1e}", round(b.abs().max().item(), 1))


def exercise_5():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("Exercise 5: skipped, the tokenizers library is not installed")
        return
    official, ours = Tokenizer.from_file(str(Q.HERE / "tokenizer.json")), Q.QwenTokenizer()
    docs = Q.test_docs("ar") + Q.test_docs("en")
    differ = sum(ours.encode(d) != official.encode(d).ids for d in docs)
    print("Exercise 5:", differ, len(docs))
    for text in (ar("nisf kub"), "x² + y²", "__init__", ar("345 riyalan")):
        a, b = ours.encode(text), official.encode(text).ids
        print("Exercise 5:", text, a == b, [ours.decode([i]) for i in a], [ours.decode([i]) for i in b])


def exercise_6():
    model, tok = Q.load(), Q.QwenTokenizer()
    for lang in ("ar", "en"):
        docs = Q.test_docs(lang)
        r = [Q.text_bits(model, tok, docs, window=w)[1] for w in (128, 512)]
        print("Exercise 6:", lang, round(r[0], 3), round(r[1], 3))


def generate_cached(model, tok, prompt, n_new=40):
    """Like Q.generate, but with a cache of keys and values, as in Chapter 31."""
    ids = tok.encode(prompt)
    stop = {tok.special["<|im_end|>"], tok.special["<|endoftext|>"]}
    cache = [None] * len(model.blocks)
    new, x, offset = [], torch.tensor([ids]), 0
    with torch.no_grad():
        for _ in range(n_new):
            h = model.emb(x)
            for i, block in enumerate(model.blocks):
                a, cache[i] = attend(block.attn, block.norm1(h), cache[i], offset)
                h = h + a
                h = h + block.ffn(block.norm2(h))
            nxt = int(model.head(model.norm(h))[0, -1].argmax())
            if nxt in stop:
                break
            new.append(nxt)
            offset += x.shape[1]
            x = torch.tensor([[nxt]])
    return tok.decode(new)


def attend(attn, x, cache, offset):
    """Qwen3's attention for new tokens, after keys and values kept from before."""
    B, T, _ = x.shape
    heads = lambda z: z.view(B, T, -1, attn.d_h).transpose(1, 2)
    q, k, v = heads(attn.W_q(x)), heads(attn.W_k(x)), heads(attn.W_v(x))
    q, k = attn.q_norm(q), attn.k_norm(k)
    i = torch.arange(attn.d_h // 2)
    theta = attn.base ** (-2 * i / attn.d_h)
    angles = torch.arange(offset, offset + T)[:, None] * theta[None, :]
    cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
    q, k = Q.rotate(q, cos, sin), Q.rotate(k, cos, sin)
    if cache is not None:
        k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
    group = attn.n_heads // k.shape[1]
    kk, vv = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    out = F.scaled_dot_product_attention(q, kk, vv, is_causal=cache is None)
    return attn.W_o(out.transpose(1, 2).reshape(B, T, -1)), (k, v)


def exercise_7():
    model, tok = Q.load(), Q.QwenTokenizer()
    prompt = Q.chat(ar("ishrah ma al-token"))
    t0 = time.perf_counter()
    a = Q.generate(model, tok, prompt, 60)
    t1 = time.perf_counter()
    b = generate_cached(model, tok, prompt, 60)
    t2 = time.perf_counter()
    print("Exercise 7:", a == b, round(t1 - t0, 1), round(t2 - t1, 1))


def exercise_8():
    model, tok = Q.load(), Q.QwenTokenizer()
    x = chat_ids(tok)
    with torch.no_grad():
        full = model(x)
        model.to(torch.bfloat16)
        half = model(x).float()
    same = (full[0].argmax(-1) == half[0].argmax(-1)).float().mean().item()
    print("Exercise 8:", round((full - half).abs().max().item(), 2), round(same, 3))
    docs = Q.test_docs("en")[:8]
    r16 = Q.text_bits(model, tok, docs)[1]
    model.float()
    r32 = Q.text_bits(model, tok, docs)[1]
    print("Exercise 8:", round(r32, 3), round(r16, 3))


ALL = {4: exercise_4, 5: exercise_5, 6: exercise_6, 7: exercise_7, 8: exercise_8}

if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or ALL:
        ALL[n]()
