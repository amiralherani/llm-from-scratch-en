"""CH31: KV tests with real lengths, and the independent CH18 reference without a cache."""
from dataclasses import replace
from pathlib import Path
import random
from unittest import TestCase, mock

import torch

from arabic_llm.kv_cache import KVCache, rectangular_causal_mask
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM, rotate_packed_positions
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
ATOL, RTOL = 3e-5, 1e-5


def full_reference(model, x):
    """The historical path; each history is an independent segment, of equal length in the batch."""
    b, t = x.shape
    with torch.inference_mode():
        return model(x, segment_ids=torch.zeros_like(x),
                     position_ids=torch.arange(t)[None, :].expand(b, t),
                     valid_mask=torch.ones_like(x, dtype=torch.bool))


class RectangularMaskTests(TestCase):
    def test_prefill(self):
        self.assertTrue(torch.equal(rectangular_causal_mask(0, 4)[0, 0],
                                    torch.ones(4, 4, dtype=torch.bool).tril()))

    def test_decode(self):
        self.assertTrue(torch.equal(rectangular_causal_mask(4, 1),
                                    torch.ones(1, 1, 1, 5, dtype=torch.bool)))

    def test_chunk(self):
        expected = torch.tensor([[1,1,1,1,0,0], [1,1,1,1,1,0], [1,1,1,1,1,1]], dtype=torch.bool)
        self.assertTrue(torch.equal(rectangular_causal_mask(3, 3)[0, 0], expected))

    def test_invalid(self):
        for p, q in ((-1,1), (1,0), (1,-1), (False,1), (0,True), (0.0,2)):
            with self.subTest(p=p, q=q), self.assertRaises(ValueError):
                rectangular_causal_mask(p, q)


class KVCacheTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                    tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")

    def setUp(self):
        self.model = PackedDecoderLM(self.cfg, seed=2031).eval()
        self.cache = KVCache(self.model)

    def ids(self, b, t, *, seed=31):
        # synthetic content IDs only; no training/test data.
        x = torch.randint(0, self.cfg.vocab_size - 3, (b, t),
                          generator=torch.Generator().manual_seed(seed))
        return x + (x >= ByteBPETokenizer.PAD_ID).long()*3

    def check_chunks(self, x, chunks, cache=None, model=None):
        cache = self.cache if cache is None else cache
        model = self.model if model is None else model
        cfg = model.config
        b, t = x.shape
        self.assertEqual(sum(chunks), t)
        reference = full_reference(model, x)
        computed = []
        seen = 0
        for n in chunks:
            old_layers = cache.layers
            z = cache.forward(x[:, seen:seen+n])
            self.assertEqual(z.shape, (b, n, cfg.vocab_size))
            self.assertEqual(z.dtype, torch.float32)
            self.assertFalse(z.requires_grad)
            self.assertTrue(z.is_inference())
            torch.testing.assert_close(z, reference[:, seen:seen+n], atol=ATOL, rtol=RTOL)
            seen += n
            self.assertEqual(cache.length, seen)
            self.assertEqual(cache.batch_size, b)
            self.assertEqual(cache.nbytes, 2 * cfg.n_layers * b * cfg.n_kv_heads
                             * seen * cfg.head_dim * 4)
            layers = cache.layers
            self.assertEqual(len(layers), cfg.n_layers)
            for k, v in layers:
                for tensor in (k, v):
                    self.assertEqual(tensor.shape, (b, cfg.n_kv_heads, seen, cfg.head_dim))
                    self.assertTrue(tensor.is_contiguous())
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel()*4)
                    self.assertTrue(torch.isfinite(tensor).all())
                    self.assertFalse(tensor.requires_grad)
            for (old_k, old_v), (k, v) in zip(old_layers, layers):
                # the stored history itself is not rotated and does not change when a new batch is appended.
                self.assertTrue(torch.equal(old_k, k[:, :, :seen-n]))
                self.assertTrue(torch.equal(old_v, v[:, :, :seen-n]))
            computed.append(z)
        torch.testing.assert_close(torch.cat(computed, dim=1), reference, atol=ATOL, rtol=RTOL)

    def test_empty_state(self):
        self.assertEqual(self.cache.length, 0)
        self.assertEqual(self.cache.nbytes, 0)
        self.assertIsNone(self.cache.batch_size)
        self.assertEqual(self.cache.layers, ())

    def test_prefill_only(self):
        self.check_chunks(self.ids(2, 7), [7])

    def test_tokenwise_batch1(self):
        self.check_chunks(self.ids(1, 9), [1]*9)

    def test_tokenwise_batch3(self):
        self.check_chunks(self.ids(3, 7), [1]*7)

    def test_prefill_then_decode(self):
        self.check_chunks(self.ids(1, 11), [8, 1, 1, 1])

    def test_chunked_batch(self):
        self.check_chunks(self.ids(2, 19), [3, 5, 1, 7, 3])

    def test_random_partitions(self):
        rng = random.Random(202631)
        for i in range(12):
            b, t = rng.randint(1, 3), rng.randint(3, 52)
            left = t
            chunks = []
            while left:
                n = rng.randint(1, min(left, 11))
                chunks.append(n)
                left -= n
            with self.subTest(b=b, t=t, chunks=chunks):
                self.cache.reset()
                self.check_chunks(self.ids(b, t, seed=i), chunks)

    def test_context_boundary_and_overflow(self):
        t = self.cfg.context_length
        self.check_chunks(self.ids(1, t), [t-3, 2, 1])
        self.assertEqual(self.cache.nbytes, 65536)
        with self.assertRaisesRegex(ValueError, "context"):
            self.cache.forward(self.ids(1, 1))
        self.assertEqual(self.cache.length, t)
        self.assertEqual(self.cache.nbytes, 65536)

    def test_batch_independence(self):
        x = self.ids(2, 15)
        a = self.cache.forward(x[:, :6])
        b = self.cache.forward(x[:, 6:])
        for i in range(2):
            single = KVCache(self.model)
            self.assertTrue(torch.equal(x[i:i+1], x[i][None, :]))
            z = torch.cat([single.forward(x[i:i+1, :6]), single.forward(x[i:i+1, 6:])], dim=1)
            torch.testing.assert_close(torch.cat((a, b), dim=1)[i:i+1], z, atol=ATOL, rtol=RTOL)

    def test_future_in_chunk_not_visible(self):
        x = self.ids(1, 5)
        self.cache.forward(x)
        shared = self.ids(1, 6, seed=43)
        altered = shared.clone()
        altered[:, 3:] = torch.where(altered[:, 3:] == 300, 301, 300)
        other = KVCache(self.model)
        other.forward(x)
        a, b = self.cache.forward(shared), other.forward(altered)
        torch.testing.assert_close(a[:, :3], b[:, :3], atol=ATOL, rtol=RTOL)
        self.assertFalse(torch.equal(a[:, 3:], b[:, 3:]))

    def test_gqa_cache_matches_full_layer_keys_values(self):
        x = self.ids(2, 12)
        raw = []
        hooks = []
        for i, block in enumerate(self.model.blocks):
            def capture(module, inputs, output, i=i, rope=block.attention.rope):
                _, k, v = output
                b, t, _ = k.shape
                shape = (b, t, self.cfg.n_kv_heads, self.cfg.head_dim)
                positions = torch.arange(t)[None, :].expand(b, t)
                raw.append((i, rotate_packed_positions(rope, k.reshape(shape).transpose(1, 2), positions),
                            v.reshape(shape).transpose(1, 2)))
            hooks.append(block.attention.qkv.register_forward_hook(capture))
        try:
            full_reference(self.model, x)
        finally:
            for hook in hooks:
                hook.remove()
        self.cache.forward(x[:, :4])
        self.cache.forward(x[:, 4:9])
        self.cache.forward(x[:, 9:])
        for (i, k_expected, v_expected), (k, v) in zip(raw, self.cache.layers):
            self.assertLess(i, self.cfg.n_layers)
            torch.testing.assert_close(k, k_expected, atol=ATOL, rtol=RTOL)
            torch.testing.assert_close(v, v_expected, atol=ATOL, rtol=RTOL)

    def test_only_new_chunk_projected(self):
        seen = []
        hooks = [block.attention.qkv.register_forward_pre_hook(
            lambda module, args: seen.append(tuple(args[0].shape))) for block in self.model.blocks]
        try:
            x = self.ids(2, 9)
            self.cache.forward(x[:, :6])
            self.cache.forward(x[:, 6:7])
            self.cache.forward(x[:, 7:])
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(seen, [(2,6,64)]*2 + [(2,1,64)]*2 + [(2,2,64)]*2)

    def test_reset_and_new_batch(self):
        x = self.ids(2, 7)
        self.cache.forward(x)
        self.cache.reset()
        self.test_empty_state()
        self.check_chunks(self.ids(1, 5, seed=83), [2,3])

    def test_isolated_sessions(self):
        a, b = self.ids(1, 7), self.ids(1, 10, seed=38)
        other = KVCache(self.model)
        self.cache.forward(a[:, :4])
        other.forward(b[:, :3])
        za = self.cache.forward(a[:, 4:])
        zb = other.forward(b[:, 3:])
        torch.testing.assert_close(za, full_reference(self.model, a)[:, 4:], atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(zb, full_reference(self.model, b)[:, 3:], atol=ATOL, rtol=RTOL)
        self.assertEqual((self.cache.length, other.length), (7,10))

    def test_inspection_returns_isolated_snapshots(self):
        self.cache.forward(self.ids(1, 3))
        orig = self.cache.layers
        copies = self.cache.layers
        with torch.inference_mode():
            for k, v in copies:
                k.zero_()
                v.zero_()
        actual = self.cache.layers
        for (k, v), (orig_k, orig_v) in zip(actual, orig):
            self.assertTrue(torch.equal(k, orig_k))
            self.assertTrue(torch.equal(v, orig_v))

    def test_invalid_inputs_do_not_commit(self):
        self.cache.forward(self.ids(1, 4))
        before = self.cache.layers
        inputs = (
            None, [4,5], torch.tensor([4,5]), torch.empty(1,0,dtype=torch.long),
            torch.tensor([[4.0]]), torch.tensor([[-1]]),
            torch.tensor([[self.cfg.vocab_size]]), torch.tensor([[self.model.pad_id]]),
            self.ids(2, 1), self.ids(1, self.cfg.context_length),
            torch.empty((1,1),device="meta",dtype=torch.long),
            torch.tensor([[3]]).to_sparse(),
        )
        for x in inputs:
            with self.subTest(input_type=type(x), shape=getattr(x,"shape",None)):
                with self.assertRaises((TypeError, ValueError)):
                    self.cache.forward(x)
                self.assertEqual(self.cache.length, 4)
                for (k,v),(old_k,old_v) in zip(self.cache.layers,before):
                    self.assertTrue(torch.equal(k,old_k))
                    self.assertTrue(torch.equal(v,old_v))

    def test_special_ids_bos_eos_allowed(self):
        # the low level is not a chat template; EOS in a project's chat history.
        self.check_chunks(torch.tensor([[ByteBPETokenizer.BOS_ID,4,ByteBPETokenizer.EOS_ID,5]]), [2,2])

    def test_no_model_state_or_rng_changes(self):
        parameters = {n:(p.detach().clone(),p._version,p.data_ptr()) for n,p in self.model.named_parameters()}
        rng = torch.get_rng_state().clone()
        self.cache.forward(self.ids(2, 3))
        self.cache.forward(self.ids(2, 1))
        for name, parameter in self.model.named_parameters():
            old, version, ptr = parameters[name]
            self.assertTrue(torch.equal(old, parameter))
            self.assertEqual((version,ptr),(parameter._version,parameter.data_ptr()))
            self.assertIsNone(parameter.grad)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(any(m.training for m in self.model.modules()))

    def test_reject_training_or_mixed_mode(self):
        self.model.train()
        with self.assertRaisesRegex(ValueError,"eval"):
            self.cache.forward(self.ids(1, 2))
        self.model.eval()
        self.model.blocks[1].ffn.train()
        with self.assertRaisesRegex(ValueError,"eval"):
            self.cache.forward(self.ids(1, 2))
        self.test_empty_state()

    def test_reject_bad_model(self):
        with self.assertRaises(TypeError):
            KVCache(torch.nn.Linear(4,4))
        for kwargs in ({"dtype":torch.float64}, {"backend":"sdpa_auto"}):
            bad = KVCache(PackedDecoderLM(self.cfg, **kwargs).eval())
            with self.assertRaises(ValueError):
                bad.forward(self.ids(1, 2))
            self.assertEqual(bad.length,0)

    def test_stale_parameter_revision(self):
        x = self.ids(1, 4)
        self.cache.forward(x[:, :2])
        with torch.no_grad():
            self.model.token_embedding.weight[4, 0].add_(0.01)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.cache.forward(x[:, 2:])
        self.assertEqual(self.cache.length, 2)
        self.cache.reset()
        self.check_chunks(x, [2,2])

    def test_stale_rope_or_normalization(self):
        x = self.ids(1, 4)
        self.cache.forward(x[:, :2])
        self.model.blocks[0].attention.rope.base = 20000.0
        with self.assertRaisesRegex(ValueError, "changed"):
            self.cache.forward(x[:, 2:])
        self.assertEqual(self.cache.length, 2)
        self.cache.reset()
        self.check_chunks(x, [2,2])

    def test_failure_in_late_layer_is_transactional(self):
        x = self.ids(2, 6)
        self.cache.forward(x[:, :4])
        original = self.cache.layers
        original_bytes = self.cache.nbytes
        with mock.patch.object(self.model.blocks[-1].ffn, "forward", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.cache.forward(x[:, 4:])
        self.assertEqual((self.cache.length,self.cache.nbytes), (4,original_bytes))
        for (k,v),(k0,v0) in zip(self.cache.layers,original):
            self.assertTrue(torch.equal(k,k0))
            self.assertTrue(torch.equal(v,v0))
        actual = self.cache.forward(x[:, 4:])
        torch.testing.assert_close(actual, full_reference(self.model,x)[:,4:], atol=ATOL, rtol=RTOL)

    def test_untied_head_mha_and_mqa(self):
        for h in (1,4):
            with self.subTest(h=h):
                cfg = replace(self.cfg, n_kv_heads=h, tie_embeddings=False)
                model = PackedDecoderLM(cfg, seed=2031).eval()
                self.check_chunks(self.ids(2,7), [2,3,2], cache=KVCache(model), model=model)

    def test_external_autocast_disabled(self):
        x = self.ids(1, 9)
        expected = full_reference(self.model, x)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = torch.cat((self.cache.forward(x[:, :7]),self.cache.forward(x[:, 7:])),dim=1)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, atol=ATOL,rtol=RTOL)
