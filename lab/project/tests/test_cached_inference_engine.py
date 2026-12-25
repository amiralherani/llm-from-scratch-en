"""CH31: checking the cache in the same generation request, on top of the real cache core."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from arabic_llm.cached_inference_engine import CachedInferenceEngine, CachedInferenceResult
from arabic_llm.chat_generation import ChatGenerationResult
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.inference_engine import InferenceEngine, InferenceResult
from arabic_llm.kv_cache import KVCache
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.sampling import SamplingConfig
from arabic_llm.tokenizer import ByteBPETokenizer
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PAD, BOS, EOS = 256, 257, 258


def completion(result):
    """The semantic fields only; the work counters differ from CH30 on purpose."""
    return ChatGenerationResult(
        result.prompt_ids, result.generated_ids, result.ids,
        result.text, result.utf8_valid, result.stop_reason,
    )


class CachedInferenceEngineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tokenizer.json"
        self.tokenizer = ByteBPETokenizer()
        self.tokenizer.save(self.path)
        self.cfg = ModelConfig(
            profile="cached_engine_test", vocab_size=259, context_length=96,
            d_model=8, n_layers=2, n_q_heads=2, n_kv_heads=1, head_dim=4,
            ffn_hidden_dim=16, binding_mode="frozen",
            tokenizer_sha256=sha256(self.path.read_bytes()).hexdigest(),
        )
        self.history = [
            Message("user", ar("marhaban")),
            Message("assistant", "\u0623\u0647\u0644\u0627\u064b"),
            Message("user", "A"),
        ]
        self.build()

    def build(self, context=None):
        cfg = self.cfg if context is None else replace(self.cfg, context_length=context)
        self.model = PackedDecoderLM(cfg, seed=23)
        self.engine = CachedInferenceEngine(self.model, self.tokenizer, tokenizer_path=self.path)
        self.reference = InferenceEngine(self.model, self.tokenizer, tokenizer_path=self.path)

    def check_counters(self, result):
        self.assertIsInstance(result, InferenceResult)
        self.assertIsInstance(result, CachedInferenceResult)
        p, n = len(result.prompt_ids), len(result.generated_ids)
        prefill = p if n else 0
        decode = max(n - 1, 0)
        positions = prefill + decode
        cfg = self.model.config
        bytes_per_pos = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 4
        self.assertEqual(result.prefill_calls, int(n > 0))
        self.assertEqual(result.decode_calls, decode)
        self.assertEqual(result.forward_calls, n)
        self.assertEqual(result.prefill_token_positions, prefill)
        self.assertEqual(result.decode_token_positions, decode)
        self.assertEqual(result.forward_token_positions, positions)
        self.assertEqual(result.peak_cache_bytes, bytes_per_pos * positions)

    def script(self, rows):
        """Replacing the logits after a real cache step, to force given stop branches."""
        rows = iter(rows)
        self.seen = []
        original = KVCache.forward

        def forward(cache, x):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(any(m.training for m in self.model.modules()))
            logits = original(cache, x)
            self.seen.append((cache, tuple(x[0].tolist()), cache.length, cache.nbytes))
            row = next(rows)
            if isinstance(row, int):
                row = {row: 100.0}
            output = torch.zeros_like(logits)
            for i, value in row.items():
                output[0, -1, i] = value
            return output

        return mock.patch.object(KVCache, "forward", new=forward)

    def test_actual_parity_multiple_modes_and_unchanged_weights(self):
        self.model.blocks[0].eval()
        flags = [m.training for m in self.model.modules()]
        before = {k:v.clone() for k,v in self.model.state_dict().items()}
        rng = torch.random.get_rng_state().clone()
        for sampling in (
            SamplingConfig(),
            SamplingConfig(temperature=1.0),
            SamplingConfig(temperature=0.7),
            SamplingConfig(temperature=0.9, top_k=20),
            SamplingConfig(temperature=1.0, top_p=0.9),
            SamplingConfig(temperature=1.0, top_k=20, top_p=0.9),
        ):
            with self.subTest(sampling=sampling):
                kw = dict(max_new_tokens=6, sampling=sampling, seed=7)
                expected = self.reference.generate_chat(self.history, **kw)
                actual = self.engine.generate_chat(self.history, **kw)
                self.assertEqual(completion(actual), completion(expected))
                self.check_counters(actual)
                self.assertLessEqual(actual.forward_token_positions, expected.forward_token_positions)
                self.assertEqual([m.training for m in self.model.modules()], flags)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(torch.equal(v, before[k]) for k,v in self.model.state_dict().items()))

    def test_prefill_and_single_token_decode_with_history_and_eos(self):
        with self.script([{PAD:99., BOS:98., 65:97.}, 66, EOS]):
            result = self.engine.generate_chat(self.history, max_new_tokens=9)
        prompt = encode_prompt(self.tokenizer, self.history, max_tokens=96).ids
        self.assertEqual(result.prompt_ids, prompt)
        self.assertEqual(prompt.count(EOS), 3)
        self.assertEqual(result.generated_ids, (65, 66, EOS))
        self.assertEqual(result.ids, prompt + result.generated_ids)
        self.assertEqual(result.text, "AB")
        self.assertTrue(result.utf8_valid)
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual([x[1] for x in self.seen], [prompt, (65,), (66,)])
        self.assertEqual([x[2] for x in self.seen], [len(prompt)+i for i in range(3)])
        self.assertEqual(result.peak_cache_bytes, max(x[3] for x in self.seen))
        self.assertTrue(all(entry[0] is self.seen[0][0] for entry in self.seen))
        self.assertEqual(self.seen[0][0].length, 0)  # a real reset after the request
        self.check_counters(result)

    def test_request_isolation_and_local_rng(self):
        cfg = SamplingConfig(temperature=0.8, top_k=3, top_p=0.6)
        row = {65:10., 66:10., 67:10.}
        rng = torch.random.get_rng_state().clone()
        with self.script([row]*12):
            first = self.engine.generate_ids([BOS], max_new_tokens=4, sampling=cfg, seed=17)
            middle = self.engine.generate_ids([BOS, 73], max_new_tokens=4, sampling=cfg, seed=18)
            last = self.engine.generate_ids([BOS], max_new_tokens=4, sampling=cfg, seed=17)
        self.assertEqual(first, last)
        self.assertTrue(set(first.generated_ids).issubset({65,66}))
        self.assertEqual([x[1] for x in self.seen[::4]], [(BOS,), (BOS,73), (BOS,)])
        self.assertEqual(len({id(x[0]) for x in self.seen}), 3)
        self.assertTrue(all(x[0].length == 0 and x[0].nbytes == 0 for x in self.seen))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        for result in (first,middle,last):
            self.check_counters(result)

    def test_zero_and_full_context_make_no_cache_object(self):
        self.build(context=3)
        with mock.patch("arabic_llm.cached_inference_engine.KVCache", side_effect=AssertionError("unexpected cache")):
            for prompt, budget, reason in (([BOS], 0, "max_new_tokens"),
                                           ([BOS,65,EOS], 0, "context_limit"),
                                           ([BOS,65,EOS], 9, "context_limit")):
                with self.subTest(prompt=prompt,budget=budget):
                    result = self.engine.generate_ids(prompt, max_new_tokens=budget)
                    self.assertEqual(result.generated_ids, ())
                    self.assertEqual(result.text, "")
                    self.assertEqual(result.stop_reason, reason)
                    self.check_counters(result)

    def test_stop_priority_and_last_token_not_forwarded(self):
        self.build(context=3)
        for token, prompt, reason in ((EOS, [BOS,65], "eos"),
                                       (65, [BOS,65], "context_limit"),
                                       (65, [BOS], "max_new_tokens")):
            with self.subTest(token=token,prompt=prompt):
                with self.script([token]):
                    r = self.engine.generate_ids(prompt,max_new_tokens=1)
                self.assertEqual(r.stop_reason,reason)
                self.assertEqual(r.generated_ids,(token,))
                self.assertEqual([x[1] for x in self.seen],[tuple(prompt)])
                self.check_counters(r)

    def test_utf8_error_preserves_ids(self):
        with self.script([255, EOS]):
            result = self.engine.generate_ids([BOS, EOS], max_new_tokens=5)
        self.assertEqual(result.generated_ids,(255, EOS))
        self.assertEqual(result.text,"\ufffd")
        self.assertFalse(result.utf8_valid)
        self.assertEqual(result.stop_reason,"eos")
        self.check_counters(result)

    def test_failed_request_resets_cache_and_restores_mixed_modes(self):
        self.model.blocks[0].eval()
        flags = [m.training for m in self.model.modules()]
        with self.script([65, {65:float("nan")}]):
            with self.assertRaisesRegex(ValueError,"finite"):
                self.engine.generate_ids([BOS],max_new_tokens=2)
        self.assertEqual(len(self.seen),2)  # the failure after the memory has really grown
        cache = self.seen[0][0]
        self.assertEqual(cache.length,0)
        self.assertEqual(cache.nbytes,0)
        self.assertEqual([m.training for m in self.model.modules()],flags)
        with self.script([65,EOS]):
            result = self.engine.generate_ids([BOS],max_new_tokens=2)
        self.assertIsNot(cache,self.seen[0][0])
        self.assertEqual(result.generated_ids,(65,EOS))
        self.check_counters(result)
        self.assertEqual([m.training for m in self.model.modules()],flags)
        with mock.patch.object(KVCache,"forward",return_value=torch.zeros(1,1,1)):
            with self.assertRaisesRegex(ValueError,"cached logits"):
                self.engine.generate_ids([BOS])
        self.assertEqual([m.training for m in self.model.modules()],flags)

    def test_prompt_validation_even_without_generation(self):
        for bad in ([],[65],[BOS,PAD],[BOS,BOS],[BOS,-1],[BOS,259],[BOS,False],
                    [BOS,1.0],[float(BOS)],[BOS]+[65]*96):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.engine.generate_ids(bad,max_new_tokens=0)
        for bad in ("abc",b"abc",None,torch.tensor([BOS])):
            with self.subTest(bad=bad),self.assertRaises(TypeError):
                self.engine.generate_ids(bad,max_new_tokens=0)
        with self.assertRaisesRegex(ValueError,"silent truncation"):
            self.engine.generate_chat([Message("user","x"*1000)])

    def test_parameter_validation_even_without_generation(self):
        for kwargs in (dict(max_new_tokens=True),dict(max_new_tokens=-1),dict(seed=True),
                       dict(seed=2**63),dict(seed=-1),dict(sampling=SamplingConfig(top_k=258))):
            kw = {"max_new_tokens":0,**kwargs}
            with self.subTest(kwargs=kw),self.assertRaises(ValueError):
                self.engine.generate_ids([BOS],**kw)
        with self.assertRaises(TypeError):
            self.engine.generate_ids([BOS],sampling=None,max_new_tokens=0)

    def test_revalidate_bound_mapping_and_backend_dtype(self):
        self.model.set_attention_backend("sdpa_auto")
        with self.assertRaisesRegex(ValueError,"sdpa_math"):
            self.engine.generate_ids([BOS],max_new_tokens=0)
        self.model.set_attention_backend("sdpa_math")
        self.model.double()
        with self.assertRaisesRegex(ValueError,"float32"):
            self.engine.generate_ids([BOS],max_new_tokens=0)
        self.path.write_bytes(self.path.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            self.engine.generate_ids([BOS],max_new_tokens=0)
        design = PackedDecoderLM(replace(self.cfg,binding_mode="design_only",tokenizer_sha256=None))
        with self.assertRaisesRegex(ValueError,"frozen"):
            CachedInferenceEngine(design,self.tokenizer)

    def test_reference_next_logits_still_available(self):
        self.model.eval()
        self.assertTrue(torch.equal(self.engine.next_logits([BOS,EOS,65]),
                                    self.reference.next_logits([BOS,EOS,65])))
