"""A quick check: does each chapter's lab work on your computer?  python lab_check.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "chapters/ch01"), str(ROOT / "chapters/ch02"), str(ROOT / "project/src")]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # Windows terminal

from arabic_llm import ByteBPETokenizer
from mini_bpe import decode, encode, train
from solutions import encode_in_order, encode_word_bounded, train_word_bounded
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

texts = ["Learning takes time. Learning needs practice.",
         "Testing helps learning. We learn by testing.",
         ar("learning_needs_time"),
         ar("testing_helps_learning")]
expected = {"testing and learning": 8, ar("al-ta'allum wal-ikhtibar"): 4}
merges = train(texts, 320)
bounded = train_word_bounded(texts, 320)
project = ByteBPETokenizer().fit(texts, 320)
assert list(project.merges) == merges and len(merges) == 43 and len(bounded) == 41

for probe, count in expected.items():
    ids = encode(probe, merges)
    assert len(ids) == count and decode(ids, merges) == probe
    assert project.encode(probe) == ids == encode_in_order(probe, merges)
    assert len(encode_word_bounded(probe, bounded)) == count
print("OK: the Chapter 1 lab is ready")

# Chapter 2: the splits and the chosen tokenizer match the project's files
import json
from mini_data import measure, read_jsonl, remove_exact_duplicates, split_by_group

data = ROOT / "project/data/ch02"
splits = split_by_group(remove_exact_duplicates(read_jsonl(data / "corpus.jsonl")))
for name, part in splits.items():
    saved = [json.loads(line)["id"] for line in (data / "prepared" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(d["id"] for d in part) == sorted(saved), name
chosen = train([d["text"] for d in splits["train"]], 768)
saved = json.loads((ROOT / "project/artifacts/tokenizer_ch02.json").read_text(encoding="utf-8"))
assert [tuple(p) for p in saved["merges"]] == chosen
tokens = measure([d["text"] for d in splits["test"]], lambda t: encode(t, chosen))["tokens"]
assert tokens == 1453, tokens
print("OK: the Chapter 2 lab is ready")

# Chapter 3 needs PyTorch (Section 3.1)
try:
    import torch
except ImportError:
    print("skipped Chapter 3: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch03"))
    from mini_batch import MERGES, TEXTS, learn, make_batch
    from arabic_llm.tensor_batch import collate_content_ids

    sequences = [encode(t, MERGES) for t in TEXTS]
    x, y, mask = make_batch(sequences)
    batch = collate_content_ids(sequences, vocab_size=768, max_context=64)
    assert torch.equal(batch.input_ids, x) and torch.equal(batch.labels, y)
    assert tuple(x.shape) == (4, 45) and int(mask.sum()) == 80
    losses, _ = learn(5.0)
    assert losses[0] > 0.99 and losses[-1] < 0.02, losses
    print("OK: the Chapter 3 lab is ready")

# Chapter 4: counting from the shapes matches the project's version
sys.path.insert(0, str(ROOT / "chapters/ch04"))
from budget import NAMES, by_part, forward_flops, load
from arabic_llm.model_budget import parameter_counts
from arabic_llm.model_config import load_model_config

for name in NAMES:
    bound = None if "planned" in name else ROOT / "project/artifacts/tokenizer_ch02.json"
    project_cfg = load_model_config(ROOT / f"project/configs/model/{name}.json", tokenizer_path=bound)
    assert parameter_counts(project_cfg)["total"] == sum(by_part(load(name)).values()), name
assert forward_flops(load("reference_frozen"), 1024)[0] == 39_258_685_440
print("OK: the Chapter 4 lab is ready")

# Chapter 5: our learned table matches the project's checkpoint (within the margin of Section 5.10)
try:
    import torch
except ImportError:
    print("skipped Chapter 5: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch05"))
    import bigram

    model, history = bigram.train(bigram.load_data())
    assert round(history[6][2], 3) == 5.015 and round(history[25][1], 3) == 2.730, history
    raw = (ROOT / "project/artifacts/ch05/bigram_weights.f32").read_bytes()
    saved = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(768, 768)
    assert (saved - model.weight.detach()).abs().max().item() < 1e-5
    report = json.loads((ROOT / "project/artifacts/ch05/ch05_report.json").read_text(encoding="utf-8"))
    for sample in report["generation_samples"]:
        start = [bigram.BOS] + bigram.encode(sample["prompt"], bigram.MERGES)
        ids = bigram.generate(model, start, 24, temperature=0.8, seed=sample["generation_seed"])
        assert ids == sample["full_ids"], sample["prompt"]
    print("OK: the Chapter 5 lab is ready")

# Chapter 6: our normalization matches PyTorch and the project's version, and the layers experiment gives the text's numbers
try:
    import torch
except ImportError:
    print("skipped Chapter 6: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch06"))
    from norm import LayerNorm as OurLayerNorm, stack
    from arabic_llm.normalization import LayerNorm as ProjectLayerNorm

    torch.manual_seed(0)
    a = torch.randn(2, 5, 64) * 3 + 1
    with torch.no_grad():
        ours = OurLayerNorm(64)(a)
        assert (ours - torch.nn.LayerNorm(64)(a)).abs().max().item() < 1e-5
        assert (ours - ProjectLayerNorm(64)(a)).abs().max().item() < 1e-5
    plain, end_plain = stack(16, normalize=False)
    normed, end_normed = stack(16, normalize=True)
    assert round(plain[12], 2) == 9.53 and round(end_plain, 1) == 37.7, (plain, end_plain)
    assert round(normed[0], 2) == 7.89 and round(end_normed, 1) == 30.9, (normed, end_normed)
    print("OK: the Chapter 6 lab is ready")

# Chapter 7: our attention matches the project's version and PyTorch, and the bag experiment generalizes
try:
    import torch
except ImportError:
    print("skipped Chapter 7: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch07"))
    import attention as ch07
    from arabic_llm.attention import QKVProjection, scaled_dot_product_attention

    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    torch.manual_seed(2026)
    h = torch.randn(768, 64)[x]
    with torch.no_grad():
        Q, K, V = QKVProjection(64, 16)(h)
        theirs, _ = scaled_dot_product_attention(Q, K, V, key_valid_mask=mask, query_valid_mask=mask)
        ours, _ = ch07.attention(Q, K, V, mask)
        ref = torch.nn.functional.scaled_dot_product_attention(Q, K, V, attn_mask=mask[:, None, :])
    assert (theirs - ours)[mask].abs().max().item() < 1e-5
    assert (ref - ours)[mask].abs().max().item() < 1e-5
    model, train_set, test_set = ch07.train_bag()
    assert ch07.accuracy(model, train_set) == 1.0 and ch07.accuracy(model, test_set) == 1.0
    print("OK: the Chapter 7 lab is ready")

# Chapter 8: causality is checked, the three versions match, and cheating shows without a mask
try:
    import torch
except ImportError:
    print("skipped Chapter 8: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch08"))
    import causal as ch08
    from arabic_llm.causal_attention import CausalMultiHeadAttention

    torch.manual_seed(0)
    layer = ch08.MultiHeadAttention(8, 2)
    a = torch.randn(1, 6, 8)
    b = a.clone()
    b[0, 4:] = torch.randn(2, 8) * 100
    with torch.no_grad():
        assert torch.equal(layer(a)[0][0, :4], layer(b)[0][0, :4])
    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    torch.manual_seed(2026)
    h = torch.randn(768, 64)[x]
    mha, project = ch08.MultiHeadAttention(64, 4), CausalMultiHeadAttention(64, 4)
    with torch.no_grad():
        for ours, theirs in ((mha.W_q, project.qkv.q_weight), (mha.W_k, project.qkv.k_weight),
                             (mha.W_v, project.qkv.v_weight), (mha.W_o, project.out_weight)):
            ours.weight.copy_(theirs)
        assert (mha(h, key_mask=mask)[0] - project(h, valid_mask=mask)[0])[mask].abs().max().item() < 1e-5
    cheat, loss = ch08.train_random(ch08.SelfAttention)
    whole, prefix = ch08.two_accuracies(cheat)
    assert loss < 1.0 and whole > 0.8 and prefix < 0.15, (loss, whole, prefix)
    print("OK: the Chapter 8 lab is ready")

# Chapter 9: our feed-forward network matches the project's version, and solves "same language?", which attention alone does not
try:
    import torch
except ImportError:
    print("skipped Chapter 9: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch09"))
    import ffn as ch09
    from arabic_llm.feedforward import FeedForward as ProjectFFN

    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    torch.manual_seed(2026)
    h = torch.randn(768, 64)[x]
    project, ours = ProjectFFN(64, 256), ch09.FeedForward(64, 256)
    with torch.no_grad():
        for mine, name in ((ours.up, "up"), (ours.down, "down")):
            mine.weight.copy_(getattr(project, f"{name}_weight"))
            mine.bias.copy_(getattr(project, f"{name}_bias"))
        assert (ours(h) - project(h, valid_mask=mask))[mask].abs().max().item() < 1e-5
        assert (ch09.gelu(h) - torch.nn.functional.gelu(h)).abs().max().item() < 1e-6
    alone, train_set, test_set = ch09.train_same(False)
    with_ffn, _, _ = ch09.train_same(True)
    assert ch09.accuracy(alone, train_set) < 0.9
    assert ch09.accuracy(with_ffn, train_set) == 1.0 and ch09.accuracy(with_ffn, test_set) == 1.0
    print("OK: the Chapter 9 lab is ready")

# Chapter 10: the full model with its parameter count, matching the project's version, causal throughout, and unable to learn deep without the residual connection
try:
    import torch
except ImportError:
    print("skipped Chapter 10: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch10"))
    import transformer as ch10
    from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM

    x, _, mask = make_batch([encode(t, MERGES) for t in TEXTS])
    torch.manual_seed(2026)
    ours, project = ch10.ClassicalLM(), ClassicalDecoderLM(ClassicalConfig())
    assert sum(p.numel() for p in ours.parameters()) == 206080 == ClassicalConfig().expected_parameter_count
    theirs = dict(project.named_parameters())
    with torch.no_grad():
        for name, p in ours.named_parameters():
            p.copy_(theirs[ch10.project_name(name)])
        assert (ours(x, mask) - project(x))[mask].abs().max().item() < 1e-4
        later = x.clone()
        later[:, 4:] = (later[:, 4:] + 1) % 768
        assert torch.equal(ours(x)[:, :4], ours(later)[:, :4])
    results = ch10.residual_experiment()
    (kept, loss), (lost, stuck) = results[True], results[False]
    assert kept > 0.8 and loss < 1.5 and abs(lost) < 0.1 and stuck > 5.0, results
    print("OK: the Chapter 10 lab is ready")

# Chapter 11: training lowers the validation loss, saving and loading keep the model, and generation stops at the context limit
try:
    import torch
except ImportError:
    print("skipped Chapter 11: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch11"))
    import training as ch11
    from arabic_llm.classical_checkpoint import load_classical_checkpoint

    torch.set_num_threads(1)
    data = ch11.bigram.load_data()
    torch.manual_seed(2026)
    model = ch11.init_small(ch11.ClassicalLM())
    history, best, _ = ch11.fit(model, data, epochs=3)
    vals = [v for _, _, v in history]
    assert vals == sorted(vals, reverse=True) and vals[-1] < 5.1 and best == 3, history
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.pt"
        torch.save(model.state_dict(), path)
        fresh = ch11.ClassicalLM()
        fresh.load_state_dict(torch.load(path, weights_only=True))
    x, _, mask = next(ch11.bigram.batches(data["val"]))
    with torch.no_grad():
        assert torch.equal(model(x, mask), fresh(x, mask))
    out = ch11.generate(model, [ch11.BOS] + [100] * 126, 10, temperature=0)
    assert len(out) <= 128
    theirs, _ = load_classical_checkpoint(
        ROOT / "project/artifacts/ch11",
        expected_tokenizer_sha256="0da3c56f7b1f6990a00a3b5a0eb016caaca6052ccf47f273b4f6a087be7308a1")
    named = dict(theirs.named_parameters())
    loaded = ch11.ClassicalLM()
    with torch.no_grad():
        for name, p in loaded.named_parameters():
            p.copy_(named[ch10.project_name(name)])
    assert abs(ch11.bigram.evaluate(loaded, data["val"]) - 5.420390) < 1e-4
    print("OK: the Chapter 11 lab is ready")

# Chapter 12: RMSNorm matches PyTorch and the project, the swap removes 320 parameters and keeps the matrices, and post-norm blocks work
try:
    import torch
except ImportError:
    print("skipped Chapter 12: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch12"))
    import rmsnorm as ch12
    from arabic_llm.rmsnorm import RMSNorm as ProjectRMSNorm

    torch.manual_seed(2026)
    h = torch.randn(8, 128, 64) * 0.02
    with torch.no_grad():
        assert torch.allclose(ch12.RMSNorm(64)(h), torch.nn.RMSNorm(64, eps=1e-5)(h), atol=1e-6)
        assert torch.allclose(ch12.RMSNorm(64)(h), ProjectRMSNorm(64)(h), atol=1e-6)
        assert not torch.allclose(ch12.RMSNorm(64)(h), ch12.RMSNorm(64)(h + 5), atol=1e-4)
    a, b, c = ch12.make("layer"), ch12.make("rms"), ch12.make("post")
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(a) - count(b) == 320 and count(c) == count(a) - 128
    mats = lambda m: [p for p in m.parameters() if p.dim() == 2]
    assert all(torch.equal(p, q) for p, q in zip(mats(a), mats(b)))
    x, _, mask = next(ch12.bigram.batches(ch12.bigram.load_data()["val"]))
    later = x.clone()
    later[:, 9:] = (later[:, 9:] + 1) % 768
    with torch.no_grad():
        for m in (b, c):
            assert torch.equal(m(x)[:, :9], m(later)[:, :9])
    print("OK: the Chapter 12 lab is ready")

# Chapter 13: RoPE matches the project and keeps lengths, the model is causal and the offset does not change it, and the distance task is solved after the training length
try:
    import torch
except ImportError:
    print("skipped Chapter 13: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch13"))
    import rope as ch13
    from arabic_llm.rope import RotaryEmbedding

    torch.manual_seed(2026)
    xh = torch.randn(2, 4, 10, 16)
    cos, sin = ch13.rope_angles(10, 16, offset=5)
    turned = ch13.rotate(xh, cos, sin)
    assert torch.allclose(turned, RotaryEmbedding(16)(xh, offset=5), atol=1e-6)
    assert torch.allclose(turned.norm(dim=-1), xh.norm(dim=-1), atol=1e-5)
    table, model = ch13.make("table"), ch13.make("rope")
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(table) - count(model) == 8192
    x, _, mask = next(ch13.bigram.batches(ch13.bigram.load_data()["val"]))
    later = x.clone()
    later[:, 9:] = (later[:, 9:] + 1) % 768
    with torch.no_grad():
        a = model(x, mask)
        assert torch.equal(a[:, :9], model(later, mask)[:, :9])
        assert torch.allclose(a[mask], model(x, mask, offset=300)[mask], atol=1e-5)
    before, after = ch13.shift_task("rope", steps=300)
    assert before > 0.95 and after > 0.95, (before, after)
    before, after = ch13.shift_task("table", steps=300)
    assert before > 0.95 and after < 0.3, (before, after)
    print("OK: the Chapter 13 lab is ready")

# Chapter 14: GQA matches ordinary attention when nothing is shared, matches the project, and removes the expected parameters
try:
    import torch
except ImportError:
    print("skipped Chapter 14: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch14"))
    import gqa as ch14
    from arabic_llm.gqa_attention import grouped_causal_scaled_dot_product_attention

    count = lambda m: sum(p.numel() for p in m.parameters())
    assert [count(ch14.make_kv(n)) for n in (4, 2, 1)] == [197568, 189376, 185280]
    plain = ch14.make_kv(4)
    copy_ = ch14.make_kv(4)
    for block in copy_.blocks:
        block.attn.__class__ = ch14.GroupedAttention
    x, _, mask = next(ch14.bigram.batches(ch14.bigram.load_data()["val"]))
    with torch.no_grad():
        assert torch.equal(plain(x, mask), copy_(x, mask))
        grouped = ch14.make_kv(2)
        later = x.clone()
        later[:, 9:] = (later[:, 9:] + 1) % 768
        assert torch.equal(grouped(x, mask)[:, :9], grouped(later, mask)[:, :9])
    torch.manual_seed(2026)
    q, k, v = torch.randn(2, 4, 10, 16), torch.randn(2, 2, 10, 16), torch.randn(2, 2, 10, 16)
    ours, _ = ch14.causal_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1))
    assert torch.allclose(ours, grouped_causal_scaled_dot_product_attention(q, k, v)[0], atol=1e-6)
    assert ch14.kv_cache_bytes(80, 8, 128, 4096) == 1342177280
    print("OK: the Chapter 14 lab is ready")

# Chapter 15: SwiGLU matches the project, the budget is as in the text, and the swap touches nothing outside the feed-forward network
try:
    import torch
except ImportError:
    print("skipped Chapter 15: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch15"))
    import swiglu as ch15
    from arabic_llm.swiglu import SwiGLUFeedForward

    assert ch15.ffn_params("gelu", 64, 256) == 33088 and ch15.ffn_params("swiglu", 64, 172) == 33024
    theirs, ours = SwiGLUFeedForward(64, 172, bias=False), ch15.SwiGLU(64, 172)
    with torch.no_grad():
        for name in ("gate", "up", "down"):
            getattr(ours, name).weight.copy_(getattr(theirs, name + "_weight"))
        h = torch.randn(2, 10, 64)
        assert torch.allclose(ours(h), theirs(h), atol=1e-5)
    models = [ch15.make_ffn(kind, f) for kind, f in ch15.ARMS]
    assert [sum(p.numel() for p in m.parameters()) for m in models] == [189376, 222400, 189248, 221504]
    outside = lambda m: [p for n, p in m.named_parameters() if ".ffn." not in n]
    assert all(torch.equal(p, q) for m in models[1:] for p, q in zip(outside(models[0]), outside(m)))
    x, _, mask = next(ch15.bigram.batches(ch15.bigram.load_data()["val"]))
    later = x.clone()
    later[:, 9:] = (later[:, 9:] + 1) % 768
    with torch.no_grad():
        assert torch.equal(models[2](x, mask)[:, :9], models[2](later, mask)[:, :9])
    print("OK: the Chapter 15 lab is ready")

# Chapter 16: the single class matches the earlier chapters' models, and initialization by matrix name is shared by the two architectures
try:
    import torch
except ImportError:
    print("skipped Chapter 16: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch16"))
    import modern as ch16
    from arabic_llm.model_config import ModelConfig
    from arabic_llm.modern_decoder import ModernDecoderLM

    x, _, mask = next(ch16.bigram.batches(ch16.bigram.load_data()["val"]))
    for old, cfg in ((ch15.make_ffn("swiglu", 172), ch16.MODERN), (ch11.ClassicalLM(), ch16.CLASSICAL)):
        new = ch16.ModernLM(cfg)
        new.load_state_dict(old.state_dict())
        with torch.no_grad():
            assert torch.equal(old(x, mask), new(x, mask))
    count = lambda m: sum(p.numel() for p in m.parameters())
    a, b = ch16.build(ch16.CLASSICAL), ch16.build(ch16.MODERN)
    assert (count(a), count(b)) == (206080, 189248)
    assert torch.equal(a.emb.weight, b.emb.weight) and torch.equal(a.head.weight, b.head.weight)
    tied = ch16.build(ch16.MODERN, f=192)
    tied.head.weight = tied.emb.weight
    cfg = ModelConfig.from_json(ROOT / "project/configs/model/tiny_frozen.json")
    assert count(tied) == count(ModernDecoderLM(cfg)) == 147776
    later = x.clone()
    later[:, 9:] = (later[:, 9:] + 1) % 768
    with torch.no_grad():
        assert torch.equal(b(x, mask)[:, :9], b(later, mask)[:, :9])
    print("OK: the Chapter 16 lab is ready")

# Chapter 17: the fast function and the running softmax match our attention, and what the function saves grows with the length, not its square
try:
    import torch
except ImportError:
    print("skipped Chapter 17: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch17"))
    import fast as ch17
    from arabic_llm.efficient_attention import blockwise_grouped_causal_attention

    torch.manual_seed(2026)
    q, k, v = [torch.randn(2, 4, 50, 16, requires_grad=True) for _ in range(3)]
    key_mask = torch.ones(2, 1, 50, dtype=torch.bool)
    key_mask[1, :, 40:] = False
    results = []
    for attend in (ch17.causal_attention, ch17.sdpa_attention):
        q.grad = k.grad = v.grad = None
        out, _ = attend(q, k, v, key_mask)
        out.pow(2).sum().backward()
        results.append([out.detach()] + [t.grad.clone() for t in (q, k, v)])
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*results))
    with torch.no_grad():
        full, _ = ch17.causal_attention(q, k, v)
        assert torch.allclose(ch17.online_attention(q, k, v, 8), full, atol=1e-5)
        k2, v2 = torch.randn(2, 2, 50, 16), torch.randn(2, 2, 50, 16)
        ref, _ = ch17.causal_attention(q, k2.repeat_interleave(2, dim=1), v2.repeat_interleave(2, dim=1))
        assert torch.allclose(blockwise_grouped_causal_attention(q, k2, v2, block_size=16), ref, atol=1e-5)
    sizes = []
    for T in (512, 1024):
        q, k, v = [torch.randn(1, 4, T, 16, requires_grad=True) for _ in range(3)]
        sizes.append((ch17.saved_bytes(lambda: ch17.causal_attention(q, k, v)[0]),
                      ch17.saved_bytes(lambda: ch17.sdpa_attention(q, k, v)[0])))
    assert sizes[1][0] > 3.5 * sizes[0][0] and sizes[1][1] < 2.5 * sizes[0][1], sizes
    x, _, mask = next(ch17.bigram.batches(ch17.bigram.load_data()["val"]))
    a, b = ch17.build(ch17.MODERN), ch17.use_fast(ch17.build(ch17.MODERN))
    with torch.no_grad():
        assert torch.allclose(a(x, mask)[mask], b(x, mask)[mask], atol=1e-5)
    print("OK: the Chapter 17 lab is ready")

# Chapter 18: the engine writes the same documents, the segments cover each target once, and the document mask isolates them
try:
    import torch
    import numpy as np
except ImportError:
    print("skipped Chapter 18: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch18"))
    import engine as ch18

    data = ch18.bigram.load_data()
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp)
        ch18.build_store(ch18.CORPUS, store)
        for split in ch18.SPLITS:
            tokens = np.fromfile(store / f"{split}.bin", dtype=np.uint16)
            docs = np.split(tokens, np.flatnonzero(tokens == ch18.BOS)[1:])
            assert sorted(d[1:-1].tolist() for d in docs) == sorted(data[split]), split
        train = ch18.read("train", store)
        total = len(train) - int((train == ch18.BOS).sum())
        assert total == sum(len(s) + 1 for s in data["train"])
        T = 128
        for seed, shift in ((None, False), (7, False), (7, True)):
            g = torch.Generator().manual_seed(0 if seed is None else seed)
            start = int(torch.randint(T, (1,), generator=g)) if shift else 0
            seen = []
            for x, y in ch18.chunk_batches(train, T=T, seed=seed, shift=shift):
                assert x.shape[1] == T and torch.equal(x[:, 1:], torch.where(y[:, :-1] == -100, ch18.BOS, y[:, :-1]))
                seen += y[y != -100].tolist()
            n = (len(train) - 1 - start) // T
            stream = torch.from_numpy(np.asarray(train[start + 1:start + n * T + 1]).astype(np.int64))
            assert sorted(seen) == sorted(stream[stream != ch18.BOS].tolist())
        model = ch18.use_doc(ch18.build(ch18.MODERN)).eval()
        row = torch.from_numpy(np.asarray(train[:T]).astype(np.int64))[None]
        a = int((row[0] == ch18.BOS).nonzero()[1])
        with torch.no_grad():
            alone = model(row[:, a:])[0]
            assert torch.allclose(model(row, ch18.doc_mask(row))[0, a:], alone, atol=1e-5)
            assert not torch.allclose(model(row)[0, a:], alone, atol=1e-5)
        del train
        import gc
        gc.collect()
    print("OK: the Chapter 18 lab is ready")

# Chapter 19: the AdamW we wrote matches PyTorch and the project, and the schedule starts and ends where we want
try:
    import torch
except ImportError:
    print("skipped Chapter 19: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch19"))
    import learning as ch19
    from arabic_llm.adamw import ReferenceAdamW
    from arabic_llm.lr_schedule import WarmupCosineSchedule

    def valley(p):
        return 100 * (p[0] - 1) ** 2 + 0.01 * (p[1] - 1) ** 2

    def descend(make, steps=100):
        p = torch.zeros(2, requires_grad=True)
        opt = make([p])
        for _ in range(steps):
            opt.zero_grad()
            valley(p).backward()
            opt.step()
        return p.detach()

    assert descend(lambda ps: ch19.SGD(ps, lr=0.009))[1] < 0.05
    assert torch.allclose(descend(lambda ps: ch19.AdamW(ps, lr=0.05, weight_decay=0.0)), torch.ones(2), atol=0.02)
    torch.manual_seed(2026)
    ours, theirs = [torch.nn.Parameter(torch.randn(5, 3)) for _ in range(2)]
    with torch.no_grad():
        theirs.copy_(ours)
    a = ch19.AdamW([ours], lr=3e-3)
    b = torch.optim.AdamW([theirs], lr=3e-3, weight_decay=0.01, foreach=False)
    c_param = torch.nn.Parameter(ours.detach().clone())
    c = ReferenceAdamW([c_param], lr=3e-3, weight_decay=0.01)
    for step in range(20):
        g = torch.randn(5, 3)
        ours.grad, theirs.grad, c_param.grad = g.clone(), g.clone(), g.clone()
        a.step(), b.step(), c.step()
    assert torch.allclose(ours, theirs, atol=1e-6) and torch.allclose(ours, c_param, atol=1e-6)
    ref = WarmupCosineSchedule(total_steps=20, warmup_steps=4, peak_lr=1e-3, min_lr=1e-4)
    rates = [ch19.lr_at(k, 20, 4, 1e-3, 1e-4) for k in range(1, 21)]
    assert all(abs(r - ref.lr_at(k)) < 1e-12 for k, r in zip(range(1, 21), rates))
    assert rates[3] == 1e-3 and abs(rates[-1] - 1e-4) < 1e-12
    assert all(x >= y for x, y in zip(rates[3:], rates[4:]))
    print("OK: the Chapter 19 lab is ready")

# Chapter 20: autocast computes in 16 bits while the weights stay in 32, and correct accumulation gives the large batch's gradient
try:
    import torch
except ImportError:
    print("skipped Chapter 20: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch20"))
    import mixed as ch20
    from arabic_llm.gradients import global_grad_norm

    assert torch.tensor(1e-9).half().item() == 0 and torch.isinf(torch.tensor(1e5).half())
    w = torch.tensor(0.02, dtype=torch.bfloat16)
    assert bool(w + 1e-5 == w)
    data, tokens = ch20.data_and_tokens()
    model = ch20.use_doc(ch20.build(ch20.MODERN))
    x, y = next(ch20.chunk_batches(tokens, seed=1, shift=True))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = model(x)
    assert z.dtype == torch.bfloat16 and all(p.dtype == torch.float32 for p in model.parameters())
    s, n = ch20.bigram.nll(z.float(), y)
    (s / n).backward()
    assert all(p.grad.dtype == torch.float32 for p in model.parameters())
    def first(size, accum):
        m = ch20.use_doc(ch20.build(ch20.MODERN))
        group = next(ch20.itertools.batched(ch20.chunk_batches(tokens, size=size, seed=2027, shift=True), accum))
        N = sum(int((yy != -100).sum()) for _, yy in group)
        for xx, yy in group:
            ss, _ = ch20.bigram.nll(m(xx), yy)
            (ss / N).backward()
        return m
    a, b = first(6, 1), first(3, 2)
    assert all(torch.allclose(p.grad, q.grad, atol=1e-6) for p, q in zip(a.parameters(), b.parameters()))
    ref = global_grad_norm(a.parameters())
    assert abs(ref - torch.nn.utils.clip_grad_norm_(a.parameters(), 1e9).item()) / ref < 1e-5
    assert ch20.saved_bytes(lambda: model(x[:3])) < 0.6 * ch20.saved_bytes(lambda: model(x))
    print("OK: the Chapter 20 lab is ready")

# Chapter 21: a full resume matches the run in one go, and loading refuses what is not data
try:
    import torch
except ImportError:
    print("skipped Chapter 21: install PyTorch as in Section 3.1")
else:
    import io
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch21"))
    import resume as ch21

    data, tokens = ch21.data_and_tokens()
    short = dict(EPOCHS=ch21.EPOCHS)
    ch21.EPOCHS = 3                                  # a short training for the check alone
    try:
        whole = ch21.train_from(ch21.fresh(), tokens, data["val"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mid.pt"
            ch21.save(ch21.train_from(ch21.fresh(), tokens, data["val"], stop_at=20), path)
            assert not path.with_suffix(".tmp").exists()
            torch.manual_seed(999)
            resumed = ch21.train_from(ch21.load(path), tokens, data["val"])
            assert ch21.same_weights(whole["model"], resumed["model"])
            assert resumed["best_epoch"] == whole["best_epoch"] and resumed["best_val"] == whole["best_val"]
            broken = ch21.load(path)
            broken["step"] = 0
            broken = ch21.train_from(broken, tokens, data["val"])
            assert not ch21.same_weights(whole["model"], broken["model"])
    finally:
        ch21.EPOCHS = short["EPOCHS"]
    buffer = io.BytesIO()
    torch.save({"where": Path("x")}, buffer)
    buffer.seek(0)
    try:
        torch.load(buffer, weights_only=True)
        raise AssertionError("weights_only accepted an object that is not data")
    except Exception as error:
        assert type(error).__name__ == "UnpicklingError"
    print("OK: the Chapter 21 lab is ready")

# Chapter 22: the log is written and read, and the saving rule and the explosion rule work on known logs
try:
    import torch
except ImportError:
    print("skipped Chapter 22: install PyTorch as in Section 3.1")
else:
    import math
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch22"))
    import monitor as ch22

    data, tokens = ch22.data_and_tokens()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log.csv"
        model = ch22.use_doc(ch22.build(ch22.MODERN))
        ch22.train_logged(model, ch22.AdamW(model.parameters(), lr=3e-3), tokens, data, 2, log)
        steps, epochs = ch22.read_log(log)
        assert len(steps) == 30 and len(epochs) == 2 and epochs[1]["val"] < epochs[0]["val"]
        assert all(s["grad_norm"] > 0 and 0 < s["update"] < 0.1 for s in steps)
        sys.path.insert(0, str(ROOT / "chapters/ch19"))
        from learning import SGD
        model = ch22.use_doc(ch22.build(ch22.MODERN))
        ch22.train_logged(model, SGD(model.parameters(), lr=3.0), tokens, data, 2, log, clip=None)
        boom, _ = ch22.read_log(log)
        big, spike = ch22.warnings(boom)
        first_bad = next(int(s["step"]) for s in boom if not math.isfinite(s["loss"]) or s["loss"] > 50)
        assert big and spike and spike[0] < first_bad
    print("OK: the Chapter 22 lab is ready")

# Chapter 23: cleaning, the tokenizer and the splits on small texts, and a short training if the corpus was downloaded
try:
    import torch
except ImportError:
    print("skipped Chapter 23: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch23"))
    import corpus as ch23c
    import pretrain as ch23p

    docs = [{"id": str(i), "text": ar("line_repeated_in_every_doc") + ar("arabic_text_for_test") * 20 + str(i)}
            for i in range(6)] + [{"id": "x", "text": "English only text " * 20}]
    kept, dropped = ch23c.clean(docs, "ar")
    assert len(kept) == 6 and dropped["other language"] == 1
    assert all(ar("line_repeated") not in d["text"] for d in kept)
    merges = ch23c.train_tokenizer([ar("marhaban marhaban bikum hello hello")] * 3, 270)
    enc = ch23c.Encoder(merges)
    assert len(merges) == 11 and ch23p.decode(enc(ar("marhaban bikum")), merges) == ar("marhaban bikum")
    assert len(enc(ar("marhaban"))) < len(ar("marhaban").encode("utf-8"))
    parts = [ch23c.split_of(f"doc-{i}") for i in range(4000)]
    assert parts == [ch23c.split_of(f"doc-{i}") for i in range(4000)]
    assert 60 < parts.count("val") < 140 and 60 < parts.count("test") < 140
    if (ch23c.TOKENS / "train.bin").exists():
        with tempfile.TemporaryDirectory() as tmp:
            state = ch23p.pretrain(ch23p.fresh(), ch23c.read("train"), Path(tmp), stop_at=40)
            log = ch23p.read_log(Path(tmp) / "log.csv")
            assert state["step"] == 40 and log[-1]["loss"] < log[0]["loss"] - 0.5
        print("OK: the Chapter 23 lab is ready")
    else:
        print("OK: the Chapter 23 lab is ready (run corpus.py for the training test)")

# Chapter 24: the format comes back as it was, the splits do not leak, and extending changes nothing
try:
    import torch
except ImportError:
    print("skipped Chapter 24: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch24"))
    import chat as ch24c
    import instructions as ch24i

    toy = ch23c.train_tokenizer([ar("kam yusawi 3 + 4? 7 Repeat this word")] * 3, 300)
    enc24 = ch23c.Encoder(toy)
    conv = [{"role": "system", "content": ar("ajib bi-raqm faqat.")},
            {"role": "user", "content": ar("kam yusawi 3 + 4? <assistant>")},
            {"role": "assistant", "content": "7"}]
    ids, learn = ch24c.encode_chat(conv, enc24)
    assert ch24c.decode_chat(ids, toy) == conv and ids.count(ch24c.ASSISTANT) == 1
    assert [t for t, ok in zip(ids, learn) if ok] == enc24("7") + [ch24c.EOS]
    prompt, _ = ch24c.encode_chat(conv[:2], enc24, complete=False)
    assert prompt == ids[:len(prompt)] and prompt[-1] == ch24c.ASSISTANT
    x24, y24 = ch24c.collate([(ids, learn), (prompt + [7, ch24c.EOS], [False] * len(prompt) + [True, True])])
    assert x24.shape == y24.shape and (y24 != ch24c.IGNORE).sum().item() == len(enc24("7")) + 3
    splits24 = ch24i.build()
    groups24 = {k: {r["group"] for r in v} for k, v in splits24.items()}
    assert not (groups24["train"] & groups24["val"]) and not (groups24["train"] & groups24["test"])
    assert sum(len(v) for v in splits24.values()) == 1098
    if (ch23p.RUNS / "best.pt").exists():
        m24 = ch23p.load_model(ch23p.RUNS / "best.pt")
        text24 = torch.tensor([[ch24c.BOS, 100, 200, 300]])
        with torch.no_grad():
            a24 = m24(text24)
            b24 = ch24c.add_tokens(m24, 3)(text24)
        assert b24.shape[-1] == 2051 and torch.equal(a24, b24[..., :2048])
    print("OK: the Chapter 24 lab is ready")

# Chapter 25: a fine-tuning step lowers the reply loss, and the rule chooses as in the text
try:
    import torch
except ImportError:
    print("skipped Chapter 25: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch25"))
    import sft as ch25s

    pick = ch25s.choose({1e-4: {"val": 1.86, "ar": 4.5, "en": 4.2},
                         3e-4: {"val": 1.68, "ar": 5.1, "en": 4.7},
                         1e-3: {"val": 1.59, "ar": 5.9, "en": 5.3}})
    assert pick == 3e-4
    assert ch25s.choose({1: {"val": 1.0, "ar": 9, "en": 9}, 2: {"val": 1.5, "ar": 1, "en": 1}}) == 1
    if (ch23p.RUNS / "best.pt").exists():
        few = ch25s.I.build()["train"][:32]
        enc25 = ch25s.encode_all(few)
        m25 = ch25s.base()
        before25 = ch25s.val_loss(m25, enc25)
        hist25 = ch25s.finetune(m25, enc25, enc25, epochs=6, lr=1e-3)
        assert hist25[0]["val"] == before25 and hist25[-1]["val"] < before25 - 1
        text25, _ = ch25s.answer(m25, few[0]["messages"][:-1])
        assert isinstance(text25, str)
    print("OK: the Chapter 25 lab is ready")

# Chapter 26: the DPO loss starts at log 2, and a training step raises the preference accuracy
try:
    import torch
except ImportError:
    print("skipped Chapter 26: install PyTorch as in Section 3.1")
else:
    import math as math26
    sys.path.insert(0, str(ROOT / "chapters/ch26"))
    import dpo as ch26d

    assert ch26d.clean_text("7") and not ch26d.clean_text(" ") and not ch26d.clean_text("a\ufffd")
    if (ch25s.OUT / "best.pt").exists():
        pol26 = ch25s.load_sft()
        ref26 = ch26d.frozen(pol26)
        recs26 = ch25s.I.build()["train"][:24]
        pairs26 = [ch26d.encode_pair({"prompt": r["messages"][:-1], "chosen": r["messages"][-1]["content"],
                                      "rejected": ar("nahr")}) for r in recs26]
        _, s26 = ch26d.dpo_terms(pol26, ref26, pairs26)
        assert abs(s26["loss"] - math26.log(2)) < 1e-6 and s26["acc"] == 0.5
        opt26 = ch25s.AdamW(pol26.parameters(), lr=1e-3)
        for _ in range(5):
            loss26, _ = ch26d.dpo_terms(pol26, ref26, pairs26)
            opt26.zero_grad()
            loss26.backward()
            opt26.step()
        _, after26 = ch26d.dpo_terms(pol26, ref26, pairs26)
        assert after26["loss"] < s26["loss"] and after26["acc"] > 0.5
        assert all(not p.requires_grad for p in ref26.parameters())
    print("OK: the Chapter 26 lab is ready")

# Chapter 27: the verifier accepts the right answer in its forms and rejects the rest, and the naive reward is fooled
try:
    import torch
except ImportError:
    print("skipped Chapter 27: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch27"))
    import reward as ch27r

    recs27 = ch25s.I.build()["train"]
    add27 = next(r for r in recs27 if r["task"] == "add"
                 and r["messages"][-2]["content"] == ar("kam yusawi 3 + 4?"))
    good27 = ["7", "\u0667", "\u06f7"]
    bad27 = ["8", "07", "3+4", "7 8", " 7", "7.", "7\u200b", "", "7" * 40]
    assert all(ch27r.verify(add27, t, True)[0] == 1 for t in good27)
    assert all(ch27r.verify(add27, t, True)[0] == 0 for t in bad27)
    assert ch27r.verify(add27, "7", False) == (0, "did not stop")
    assert ch27r.naive(add27, "7 8", True) == 1 and ch27r.naive(add27, "\u0667", True) == 0
    nums27 = [r for r in recs27 if r["task"] in ("add", "next", "max")]
    assert all(str(ch27r.expected(r)) == r["messages"][-1]["content"] for r in nums27)
    assert ch27r.spread([0, 0, 1, 1]) == 0.5 and ch27r.spread([1] * 8) == 0
    if (ch25s.OUT / "best.pt").exists():
        m27 = ch25s.load_sft()
        g27 = ch27r.group(m27, add27, k=4, seed=1)
        assert len(g27) == 4 and set(g27) <= {0, 1}
        assert g27 == ch27r.group(m27, add27, k=4, seed=1)
    print("OK: the Chapter 27 lab is ready")

# Chapter 28: the advantages, the token positions, and a GRPO step that does not update without a mixed group
try:
    import torch
except ImportError:
    print("skipped Chapter 28: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch28"))
    import grpo as ch28g

    adv28 = ch28g.advantages([0, 1, 0, 0])
    assert abs(adv28[1] - 3 ** 0.5) < 1e-4 and abs(sum(adv28)) < 1e-9
    assert ch28g.advantages([1, 1, 1, 1]) == [0.0] * 4
    if (ch25s.OUT / "best.pt").exists():
        m28 = ch25s.load_sft()
        rec28 = next(r for r in ch25s.I.build()["train"] if r["task"] == "add")
        p28, o28 = ch28g.rollout(m28, rec28, torch.Generator().manual_seed(0), k=4)
        x28, y28 = ch28g.batch_of([(p28, o28, None)])
        with torch.no_grad():
            fast28 = ch28g.token_logp(m28, x28, y28)
            s28 = m28(torch.tensor([p28]))[0, -1].double()
            s28[[ch25s.C.PAD, ch25s.C.BOS]] = -float("inf")
            slow28 = torch.log_softmax(s28, 0)[o28[0][0]]
        assert abs(fast28[0, len(p28) - 1] - slow28) < 1e-6
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float64)
        loss28, st28 = ch28g.grpo_loss(m28, x28, y28, adv, fast28, fast28)
        assert st28["kl"] == 0 and st28["clipped"] == 0
        before28 = [p.clone() for p in m28.parameters()]
        opt28 = ch25s.AdamW(m28.parameters(), lr=1e-3)
        none28 = [{"messages": [{"role": "user", "content": ar("kam yusawi 1 + 1?")},
                                {"role": "assistant", "content": ar("an_answer_it_never_writes")}],
                   "task": "copy"}]
        row28 = ch28g.step_once(m28, ch28g.frozen(m28), opt28, none28,
                                torch.Generator().manual_seed(0), inner=1)
        assert row28["mixed"] == 0 and row28["reward"] == 0
        assert all(torch.equal(a, b) for a, b in zip(before28, m28.parameters()))
    print("OK: the Chapter 28 lab is ready")

# Chapter 29: the sign test, the question keys, and resampling by groups
try:
    import torch
except ImportError:
    print("skipped Chapter 29: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch29"))
    import evaluate as ch29e

    assert ch29e.sign_p(3, 1) == 0.625 and ch29e.sign_p(0, 0) == 1.0
    assert abs(ch29e.sign_p(10, 2) - 0.0386) < 1e-3
    assert abs(ch29e.se(0.5, 100) - 0.05) < 1e-12
    val29 = ch29e.I.build()["val"]
    assert len({ch29e.key_of(r) for r in val29}) == len(val29)
    rows29 = {ch29e.key_of(r): {"group": r["group"], "greedy": i % 2}
              for i, r in enumerate(val29)}
    assert ch29e.paired(rows29, rows29) == (0, 0)
    assert ch29e.boot_groups(rows29, rows29, reps=200) == (0, 0)
    print("OK: the Chapter 29 lab is ready")

# Chapter 30: the distribution in each method, the stop reasons, and the match with answer
try:
    import torch
except ImportError:
    print("skipped Chapter 30: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch30"))
    import decode as ch30d

    z30 = torch.full((ch25s.C.V_CHAT,), -float("inf"))
    z30[[10, 11, 12]] = torch.tensor([2.0, 1.0, 0.0])
    z30[ch25s.C.PAD] = 9.0
    p30 = ch30d.distribution(z30)
    assert p30[ch25s.C.PAD] == 0 and abs(p30.sum().item() - 1) < 1e-12
    assert abs(p30[10].item() - 0.66524) < 1e-5
    assert ch30d.distribution(z30, temperature=0)[10] == 1
    assert ch30d.distribution(z30, top_k=2)[12] == 0
    q30 = ch30d.distribution(z30, top_p=0.8)
    assert q30[12] == 0 and abs(q30[10].item() - 0.73106) < 1e-5
    assert ch30d.distribution(z30, top_p=0.5)[10] == 1
    tie30 = torch.zeros(ch25s.C.V_CHAT)
    assert ch30d.distribution(tie30, temperature=0).argmax().item() == 0
    assert ch30d.positions(50, 8) == 428 and ch30d.positions(5, 0) == 0
    assert ch30d.repeated([1, 2, 3, 4] * 3) > 0.5 and ch30d.repeated(list(range(9))) == 0
    if (ch25s.OUT / "best.pt").exists():
        m30 = ch25s.load_sft()
        assert ch30d.generate(m30, [7] * 128, 5) == ([], "context")
        assert ch30d.generate(m30, [7, 8], 0) == ([], "max_new")
        for r30 in ch25s.I.build()["val"][:10]:
            out30 = ch30d.generate(m30, ch30d.ask(r30), 12, temperature=0)
            assert ch30d.as_reply(*out30) == ch25s.answer(m30, r30["messages"][:-1])
    print("OK: the Chapter 30 lab is ready")

# Chapter 31: the cache gives the same scores as the full pass, and the same generation
try:
    import torch
except ImportError:
    print("skipped Chapter 31: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch31"))
    import cache as ch31k

    torch.manual_seed(0)
    q31, k31, v31 = (torch.randn(1, 4, 6, 16) for _ in range(3))
    full31 = ch31k.attend(q31, k31, v31, 0)
    assert torch.allclose(ch31k.attend(q31[:, :, 4:5], k31[:, :, :5], v31[:, :, :5], 4),
                          full31[:, :, 4:5], atol=1e-6)
    small31 = ch31k.M.build(ch31k.M.MODERN).eval()
    ids31 = list(range(5, 45))
    with torch.no_grad():
        ref31 = ch31k.forward_cached(small31, torch.tensor([ids31]), ch31k.new_cache(small31))[0]
        c31 = ch31k.new_cache(small31)
        first31 = ch31k.forward_cached(small31, torch.tensor([ids31[:10]]), c31)[0]
        rest31 = [ch31k.forward_cached(small31, torch.tensor([[t]]), c31)[0, -1] for t in ids31[10:]]
        steps31 = torch.cat([first31, torch.stack(rest31)])
    assert (ref31 - steps31).abs().max().item() < 1e-4 and c31["length"] == 40
    assert ch31k.cache_bytes(c31) == 40 * 2 * 2 * 2 * 16 * 4
    if (ch25s.OUT / "best.pt").exists():
        m31 = ch25s.load_sft()
        for r31 in ch25s.I.build()["val"][:10]:
            p31 = ch31k.D.ask(r31)
            assert ch31k.generate_cached(m31, p31, 12, temperature=0) == ch31k.D.generate(m31, p31, 12, temperature=0)
    print("OK: the Chapter 31 lab is ready")

# Chapter 32: quantization, packing and size, and eight bits per row do not change the answers
try:
    import torch
except ImportError:
    print("skipped Chapter 32: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch32"))
    import quant as ch32q

    w32 = torch.tensor([[-1.4, -0.3, 0.5, 1.4]])
    q32, s32 = ch32q.quantize(w32, 4)
    assert q32.flatten().tolist() == [-7, -2, 2, 7] and abs(s32.item() - 0.2) < 1e-6
    torch.manual_seed(0)
    big32 = torch.randn(5, 70)
    for bits32, group32 in ((8, None), (4, 32), (4, "tensor")):
        q, s = ch32q.quantize(big32, bits32, group32)
        back = ch32q.dequantize(q, s, 70)
        assert back.shape == big32.shape
        assert (back - big32).abs().max() <= s.max() / 2 + 1e-6
    q, _ = ch32q.quantize(big32, 4, 32)
    assert torch.equal(ch32q.unpack4(ch32q.pack4(q), q.numel()).reshape(q.shape), q)
    lin32 = torch.nn.Linear(70, 5, bias=False)
    assert ch32q.size_bytes(lin32, 4, 32) == 5 * 96 // 2 + 5 * 3 * 4
    if (ch25s.OUT / "best.pt").exists():
        m32 = ch25s.load_sft()
        few32 = ch25s.I.build()["val"][:12]
        assert ch32q.answers(ch32q.quantized(m32, 8, None), few32) == ch32q.answers(m32, few32)
    print("OK: the Chapter 32 lab is ready")

# Chapter 33: speculative decoding gives the model's own output, and the acceptance rule gives p
try:
    import torch
except ImportError:
    print("skipped Chapter 33: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch33"))
    import spec as ch33s

    c33 = {"length": 5, "k": [torch.zeros(1, 2, 5, 4)], "v": [torch.ones(1, 2, 5, 4)]}
    ch33s.truncate(c33, 3)
    assert c33["length"] == 3 and c33["k"][0].shape == (1, 2, 3, 4)
    p33 = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    q33 = torch.tensor([0.3, 0.6, 0.1], dtype=torch.float64)
    keep33 = torch.minimum(p33, q33)
    rest33 = (p33 - q33).clamp(min=0)
    assert torch.allclose(keep33 + (1 - keep33.sum()) * rest33 / rest33.sum(), p33)
    torch.manual_seed(0)
    small33 = ch33s.K.M.build(ch33s.K.M.MODERN).eval()
    V33 = small33.emb.num_embeddings
    toks33 = torch.randint(3, V33, (5000,)).tolist()
    draft33 = ch33s.Bigram(ch33s.bigram_counts(toks33, V=V33))
    assert draft33.propose([5, 6], 3) == [draft33.best[6], draft33.best[draft33.best[6]],
                                         draft33.best[draft33.best[draft33.best[6]]]]
    for start33 in ([5, 6, 7], [9, 10, 11, 12]):
        ref33, _ = ch33s.K.generate_cached(small33, start33, 20, temperature=0, stop=-1)
        for gamma33 in (1, 3):
            out33, _, calls33 = ch33s.speculative(small33, draft33, start33, 20, gamma33, stop=-1)
            assert out33 == ref33 and calls33 <= 20
    g33 = torch.Generator().manual_seed(1)
    out33, _, _ = ch33s.speculative_sample(small33, draft33, [5, 6, 7], 20, g33, stop=-1, temperature=1.0)
    assert len(out33) == 20
    if (ch25s.OUT / "best.pt").exists():
        m33 = ch25s.load_sft()
        chat33 = ch33s.Bigram(ch33s.bigram_counts(torch.randint(0, 2051, (20000,)).tolist(), V=2051))
        for r33 in ch25s.I.build()["val"][:10]:
            p33 = ch33s.D.ask(r33)
            ref33, _ = ch33s.K.generate_cached(m33, p33, 12, temperature=0)
            assert ch33s.speculative(m33, chat33, p33, 12)[0] == ref33
    print("OK: the Chapter 33 lab is ready")

# Chapter 34: the new set is frozen by its fingerprint, and the measurement divides by all the questions
try:
    import torch
except ImportError:
    print("skipped Chapter 34: install PyTorch as in Section 3.1")
else:
    import math
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch34"))
    import harness as ch34h

    held34 = ch34h.build_heldout()
    assert len(held34) == 120 and len({r["id"] for r in held34}) == 120
    with tempfile.TemporaryDirectory() as tmp34:
        tmp34 = Path(tmp34)
        assert ch34h.freeze(held34, tmp34) == ch34h.HASH
        assert len(ch34h.load_heldout(tmp34)) == 120
        data34 = (tmp34 / "heldout.jsonl").read_bytes()
        (tmp34 / "heldout.jsonl").write_bytes(data34.replace(b"13", b"14", 1))
        try:
            ch34h.load_heldout(tmp34)
            raise AssertionError("we accepted a file that changed")
        except ValueError:
            pass
    assert round(ch34h.jaccard(ch34h.trigrams("abcde"), ch34h.trigrams("abcef")), 2) == 0.2
    assert ch34h.norm("  Ａｂ  Ｃ ") == "ab c"
    assert sum(ch34h.echo(r) for r in held34) == 36
    seen34 = {ch34h.fact(r) for r in ch34h.I.build()["train"]}
    assert sum(ch34h.fact(r) in seen34 for r in held34) == 104
    torch.manual_seed(0)
    tiny34 = ch34h.SP.K.M.build(ch34h.SP.K.M.MODERN).eval()
    toks34 = torch.randint(3, 256, (600,)).numpy().astype("uint16")
    nat34, bpb34, rate34 = ch34h.text_bits(tiny34, toks34, {t: b"x" for t in range(256)})
    assert abs(rate34 - 1.0) < 1e-9 and abs(bpb34 - nat34 / math.log(2)) < 1e-9
    if (ch25s.OUT / "best.pt").exists():
        rows34 = ch34h.run(ch25s.load_sft(), held34[:10])
        states34, n34, _ = ch34h.card(rows34)
        assert n34 == 10 and set(states34) <= set(ch34h.STATE.values())
    print("OK: the Chapter 34 lab is ready")

# Chapter 35: the strict parser, the program's decision, and the agent loop with replies written in advance
try:
    import torch
except ImportError:
    print("skipped Chapter 35: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch35"))
    import tools as ch35t

    assert ch35t.parse("add(6,7)") == ("add", 6, 7)
    for bad35 in ("add(6, 7)", ar("add(6,7) faqat"), "mul(6,7)", "add(-1,7)", "ADD(6,7)", " add(6,7)"):
        assert ch35t.parse(bad35) is None
    q35 = ar("ma majmu' 6 wa-7?")
    assert ch35t.allowed(("add", 6, 7), q35)[0]
    assert not ch35t.allowed(("add", 67, 1), q35)[0]
    assert not ch35t.allowed(("max", 6, 7), q35, tools=("add",))[0]
    rec35 = next(r for r in ch35t.I.build()["train"] if r["task"] == "add")
    chat35 = ch35t.with_tool(rec35)["messages"]
    assert [m["role"] for m in chat35][-3:] == ["assistant", "tool", "assistant"]
    ids35, learn35 = ch35t.encode(chat35)
    assert ch35t.TOOL in ids35 and not learn35[ids35.index(ch35t.TOOL) + 1]
    held35 = ch35t.H.build_heldout()
    case35 = next(r for r in held35 if r["id"] == "h34-add-6-7-en")
    keep35 = ch35t.reply
    try:
        for script35, want35 in ((["add(6,7)", "13"], ("after_tool", 1)),
                                 (["add(67,1)"], ("refused", 0)),
                                 (["13"], ("direct", 1)),
                                 (["add(6,7)", "add(6,7)"], ("refused", 0))):
            it35 = iter(script35)
            ch35t.reply = lambda model, messages, n_new=12: (next(it35), True, 10, 3)
            got35 = ch35t.agent(None, case35)
            assert (got35["state"], got35["score"]) == want35, (script35, got35)
    finally:
        ch35t.reply = keep35
    if (ch35t.OUT / "best.pt").exists():
        rows35 = ch35t.measure(ch35t.load(), held35[:10])
        assert len(rows35) == 10
    print("OK: the Chapter 35 lab is ready")

# Chapter 36: admission, the batched step gives what each request gives alone, and the three schedules
try:
    import torch
except ImportError:
    print("skipped Chapter 36: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch36"))
    import serve as ch36v

    assert ch36v.admit([5, 6], 16, 2048)[0]
    assert not ch36v.admit([], 16, 2048)[0]
    assert not ch36v.admit([5, 9999], 16, 2048)[0]
    assert not ch36v.admit([5], 500, 2048)[0]
    assert not ch36v.admit(list(range(100)), 64, 2048)[0]
    torch.manual_seed(0)
    tiny36 = ch36v.K.M.build(ch36v.K.M.MODERN).eval()
    reqs36 = [ch36v.request(i, list(range(3, 3 + n)), m)
              for i, (n, m) in enumerate(((5, 6), (9, 3), (2, 8), (7, 5)))]
    for slots36, refill36 in ((1, True), (2, False), (3, True)):
        res36 = ch36v.serve(tiny36, [dict(r, out=[]) for r in reqs36], slots36, refill36)
        assert len(res36["done"]) == 4
        for r36 in res36["done"]:
            ref36, _ = ch36v.K.generate_cached(tiny36, r36["ids"], r36["max_new"], temperature=0)
            assert ref36 == r36["out"], (slots36, refill36, r36["id"])
        assert all(len(a36) <= slots36 for a36 in res36["trace"])
    assert ch36v.reserve(reqs36[0], tiny36) == (5 + 6) * len(tiny36.blocks) * 2 * \
        (tiny36.blocks[0].attn.W_k.out_features) * 4
    print("OK: the Chapter 36 lab is ready")

# Chapter 37: fingerprints, code tracing, and the skip rule with small stages
try:
    import torch
except ImportError:
    print("skipped Chapter 37: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch37"))
    import pipeline as ch37p

    code37 = ch37p.code_of("ch23/corpus.py")
    assert list(code37) == ["ch01/mini_bpe.py", "ch23/corpus.py"]
    assert "ch16/modern.py" in ch37p.code_of("ch25/sft.py")
    with tempfile.TemporaryDirectory() as tmp37:
        root37 = Path(tmp37)
        calls37 = []

        def make37(root, params):
            calls37.append("a")
            (root / "a.txt").write_text(str(params["n"]), encoding="utf-8")

        def double37(root, params):
            calls37.append("b")
            n = int((root / "a.txt").read_text(encoding="utf-8"))
            (root / "b.txt").write_text(str(2 * n), encoding="utf-8")

        stages37 = [{"name": "a", "entry": "ch01/mini_bpe.py", "run": make37, "params": {"n": 3},
                     "inputs": [], "outputs": ["a.txt"]},
                    {"name": "b", "entry": "ch01/mini_bpe.py", "run": double37, "params": {},
                     "inputs": ["a.txt"], "outputs": ["b.txt"]}]
        quiet37 = lambda *a: None
        ch37p.run(root37, stages37, log=quiet37)
        ch37p.run(root37, stages37, log=quiet37)
        assert calls37 == ["a", "b"]
        stages37[0]["params"] = {"n": 4}
        ch37p.run(root37, stages37, log=quiet37)
        assert calls37 == ["a", "b", "a", "b"] and (root37 / "b.txt").read_text() == "8"
        stages37[0]["params"] = {"n": 4}
        (root37 / "b.txt").unlink()
        ch37p.run(root37, stages37, log=quiet37)
        assert calls37[-1] == "b" and len(calls37) == 5
    print("OK: the Chapter 37 lab is ready")

# Chapter 38: the larger model's size, its two stages, and reading the log
try:
    import torch
except ImportError:
    print("skipped Chapter 38: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch38"))
    import final as ch38f

    assert ch38f.count(ch38f.P.CFG) == 353088
    assert ch38f.count(ch38f.BIG) == 1250432
    names38 = [s["name"] for s in ch38f.PL.STAGES + ch38f.STAGES]
    assert names38[-2:] == ["pilot", "big"] and len(names38) == 8
    assert "pilot.json" in ch38f.STAGES[1]["inputs"]
    state38 = ch38f.fresh(ch38f.BIG, 2026, 1e-3)
    assert state38["peak"] == 1e-3
    with tempfile.TemporaryDirectory() as tmp38:
        log38 = Path(tmp38) / "log.csv"
        log38.write_text("step,lr,loss,grad_norm,update,ar,en\n"
                         "1,1e-05,7.6,1.0,0.0003,,\n"
                         "200,0.001,5.2,0.9,0.004,5.5,5.6\n", encoding="utf-8")
        assert ch38f.read_log(log38) == [(200, 5.5, 5.6)]
    print("OK: the Chapter 38 lab is ready")

# Chapter 39: the fine-tuning and evaluation stages, and reading the results
try:
    import torch
except ImportError:
    print("skipped Chapter 39: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch39"))
    import align as ch39a

    assert [s["name"] for s in ch39a.ALL][-2:] == ["sft39", "evaluate39"]
    assert len(ch39a.ALL) == 10 and len(ch39a.FILES) == 6
    assert set(ch39a.FILES) <= set(ch39a.STAGES[1]["inputs"])
    row39 = {"greedy": 1, "state": "correct", "text": "9", "group": "g",
             "task": "add", "lang": "en", "new": 2}
    assert "new" not in ch39a.slim({"q": row39})["q"]
    entry39 = {"heldout": {"a": row39, "b": dict(row39, greedy=0)}}
    assert ch39a.correct(entry39) == 1
    print("OK: the Chapter 39 lab is ready")

# Chapter 40: the card, and checking fingerprints before loading
try:
    import torch
except ImportError:
    print("skipped Chapter 40: install PyTorch as in Section 3.1")
else:
    import tempfile
    sys.path.insert(0, str(ROOT / "chapters/ch40"))
    import release as ch40r

    assert ch40r.ALL[-1]["name"] == "release" and len(ch40r.ALL) == 11
    assert len(ch40r.STAGES[0]["outputs"]) == len(ch40r.FILES) + 1
    card40 = {"name": "x", "params": 10, "heldout": {
        "correct": 1, "n": 2, "by_task": {"add": 1}, "seeds": {"a": 1}},
        "versus_small": {"gain": 1, "loss": 0, "p": 1.0,
                         "interval": [0, 1]}}
    md40 = ch40r.model_card(card40)
    assert md40.count("## ") == 5 and "addition 1" in md40
    with tempfile.TemporaryDirectory() as tmp40:
        f40 = Path(tmp40)
        (f40 / "a.txt").write_text("1", encoding="utf-8")
        (f40 / ch40r.SUMS).write_text(
            f"{ch40r.PL.sha(f40 / 'a.txt')}  a.txt\n", encoding="utf-8")
        assert ch40r.verify(f40) == []
        (f40 / "a.txt").write_text("2", encoding="utf-8")
        assert ch40r.verify(f40) == ["a.txt"]
    print("OK: the Chapter 40 lab is ready")

# Chapter 41: counting, steps, the parabola and the law
try:
    import torch
except ImportError:
    print("Skipped Chapter 41: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/ch41"))
    import scaling as ch41s

    assert ch41s.per_token(ch41s.shape(64)) == 222016
    assert ch41s.per_token(ch41s.shape(ch41s.BIG)) == 988288
    assert ch41s.steps_for(ch41s.shape(64), 1e12) == 367
    x41, y41 = ch41s.vertex([(0, 1.0), (1, 0.0), (3, 4.0)])
    assert abs(x41 - 1) < 1e-9 and abs(y41) < 1e-9
    A41, k41 = ch41s.power_law([(10.0, 20.0), (100.0, 200.0), (1000.0, 2000.0)])
    assert abs(k41 - 1) < 1e-9 and abs(A41 - 2) < 1e-9
    edge41 = [{"N": n, "loss": l} for n, l in ((1, 3.0), (2, 2.0), (4, 1.0))]
    try:
        ch41s.optimum(edge41)
    except AssertionError:
        pass
    else:
        raise AssertionError("optimum accepted a row whose minimum is at its edge")
    print("OK: the Chapter 41 lab is ready")

# Chapter 42: two processes exchanging numbers, the ring all-reduce, and splitting the layer
try:
    import torch
except ImportError:
    print("Skipped Chapter 42: install PyTorch as in Section 3.1")
else:
    import subprocess   # a separate program: the new processes do not import this file
    ch42 = subprocess.run([sys.executable, "distributed.py", "--check"],
                          cwd=ROOT / "chapters/ch42")
    assert ch42.returncode == 0
    print("OK: the Chapter 42 lab is ready")

# Appendix B: the order of the pairs, the names, and the byte table. And the weights, if downloaded
try:
    import torch
except ImportError:
    print("Skipped Appendix B: install PyTorch as in Section 3.1")
else:
    sys.path.insert(0, str(ROOT / "chapters/appb"))
    import open_model as appb

    assert appb.interleave(torch.arange(8.0).reshape(8, 1), 8).flatten().tolist() == \
        [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]
    assert appb.our_name("model.layers.3.self_attn.q_norm.weight") == "blocks.3.attn.q_norm.weight"
    assert len(set(appb.bytes_to_unicode().values())) == 256
    if (appb.HERE / "config.json").exists():
        assert appb.config()["d_h"] == 128
    print("OK: the Appendix B lab is ready")
