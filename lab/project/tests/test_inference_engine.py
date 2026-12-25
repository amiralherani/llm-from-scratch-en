"""CH30: engine tests on a real small model and injection of known scores."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from arabic_llm.chat_generation import ChatGenerationResult, generate_chat
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.inference_engine import InferenceEngine, InferenceResult
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.sampling import SamplingConfig
from arabic_llm.tokenizer import ByteBPETokenizer
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PAD, BOS, EOS = 256, 257, 258


class InferenceEngineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tokenizer.json"
        self.tokenizer = ByteBPETokenizer()
        self.tokenizer.save(self.path)
        self.cfg = ModelConfig(
            profile="engine_test", vocab_size=259, context_length=96,
            d_model=8, n_layers=1, n_q_heads=2, n_kv_heads=1, head_dim=4,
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
        self.engine = InferenceEngine(self.model, self.tokenizer, tokenizer_path=self.path)

    def script(self, rows):
        rows = iter(rows)
        seen = []
        self.seen = seen

        def forward(x, *, segment_ids, position_ids, valid_mask):
            self.assertEqual(x.shape[0], 1)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(any(m.training for m in self.model.modules()))
            self.assertTrue(torch.equal(segment_ids, torch.zeros_like(x)))
            self.assertTrue(torch.equal(position_ids, torch.arange(x.shape[1])[None]))
            self.assertTrue(torch.equal(valid_mask, torch.ones_like(x, dtype=torch.bool)))
            seen.append(tuple(x[0].tolist()))
            row = next(rows)
            if isinstance(row, int):
                row = {row: 100.0}
            logits = torch.zeros((1, x.shape[1], self.model.config.vocab_size))
            for i, value in row.items():
                logits[0, -1, i] = value
            return logits

        return mock.patch.object(self.model, "forward", side_effect=forward)

    def test_causal_shapes_history_eos_and_work(self):
        with self.script([{PAD: 99., BOS: 98., 65: 97.}, EOS]):
            r = self.engine.generate_chat(self.history, max_new_tokens=9)
        prompt = encode_prompt(self.tokenizer, self.history, max_tokens=96).ids
        self.assertIsInstance(r, ChatGenerationResult)
        self.assertIsInstance(r, InferenceResult)
        self.assertEqual(r.prompt_ids, prompt)
        self.assertEqual(prompt.count(EOS), 3)
        self.assertEqual(r.generated_ids, (65, EOS))
        self.assertEqual(r.ids, prompt + r.generated_ids)
        self.assertEqual(r.text, "A")
        self.assertTrue(r.utf8_valid)
        self.assertEqual(r.stop_reason, "eos")
        self.assertEqual(self.seen, [prompt, prompt + (65,)])
        self.assertEqual(r.forward_calls, 2)
        self.assertEqual(r.forward_token_positions, 2 * len(prompt) + 1)

    def test_invalid_utf8_preserves_generated_ids(self):
        with self.script([255, EOS]):
            r = self.engine.generate_ids([BOS, EOS])
        self.assertEqual(r.generated_ids, (255, EOS))
        self.assertEqual(r.text, "\ufffd")
        self.assertFalse(r.utf8_valid)
        self.assertEqual(r.stop_reason, "eos")

    def test_zero_and_context_boundaries(self):
        self.build(context=3)
        with self.script([]):
            r = self.engine.generate_ids([BOS, 65, EOS], max_new_tokens=0)
            self.assertEqual(r.stop_reason, "context_limit")
            self.assertEqual((r.forward_calls, r.forward_token_positions), (0, 0))
            self.assertEqual(r.generated_ids, ())
            r = self.engine.generate_ids([BOS], max_new_tokens=0)
            self.assertEqual(r.stop_reason, "max_new_tokens")
            self.assertEqual(r.generated_ids, ())
            self.assertEqual(r.text, "")
        with self.script([EOS]):
            r = self.engine.generate_ids([BOS, 65], max_new_tokens=1)
            self.assertEqual(r.stop_reason, "eos")
        with self.script([65]):
            r = self.engine.generate_ids([BOS, 65], max_new_tokens=1)
            self.assertEqual(r.stop_reason, "context_limit")
        with self.script([65]):
            r = self.engine.generate_ids([BOS], max_new_tokens=1)
            self.assertEqual(r.stop_reason, "max_new_tokens")

    def test_actual_tiny_greedy_and_legacy_sampling_parity(self):
        # an exact comparison of the historical fields on a real computing unit.
        modes = [m.training for m in self.model.modules()]
        self.model.blocks[0].eval()
        modes = [m.training for m in self.model.modules()]
        weights = {k: v.clone() for k, v in self.model.state_dict().items()}
        global_rng = torch.random.get_rng_state().clone()
        for sampling in (
            SamplingConfig(), SamplingConfig(temperature=0.9),
            SamplingConfig(temperature=0.7, top_k=7),
        ):
            with self.subTest(sampling=sampling):
                legacy = generate_chat(
                    self.model, self.tokenizer, self.history, tokenizer_path=self.path,
                    max_new_tokens=6, temperature=sampling.temperature,
                    top_k=sampling.top_k, seed=7,
                )
                actual = self.engine.generate_chat(
                    self.history, max_new_tokens=6, sampling=sampling, seed=7
                )
                self.assertEqual(
                    ChatGenerationResult(
                        actual.prompt_ids, actual.generated_ids, actual.ids,
                        actual.text, actual.utf8_valid, actual.stop_reason
                    ),
                    legacy,
                )
                n = len(actual.generated_ids)
                self.assertEqual(actual.forward_calls, n)
                self.assertEqual(actual.forward_token_positions, n*len(actual.prompt_ids) + n*(n-1)//2)
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        self.assertEqual([m.training for m in self.model.modules()], modes)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(torch.equal(v, weights[k]) for k, v in self.model.state_dict().items()))

    def test_top_p_seed_local(self):
        row = {65: 10., 66: 10., 67: 10.}
        cfg = SamplingConfig(temperature=0.8, top_k=3, top_p=0.6)
        state = torch.random.get_rng_state().clone()
        with self.script([row] * 6):
            first = self.engine.generate_ids([BOS], max_new_tokens=6, sampling=cfg, seed=7)
        with self.script([row] * 6):
            second = self.engine.generate_ids([BOS], max_new_tokens=6, sampling=cfg, seed=7)
        self.assertEqual(first, second)
        self.assertTrue(set(first.generated_ids).issubset({65,66}))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_logits_direct_hook_matches_model(self):
        ids = [BOS, EOS, 65]
        self.model.eval()
        x = torch.tensor([ids])
        with torch.inference_mode():
            expected = self.model(x, segment_ids=torch.zeros_like(x), position_ids=torch.arange(x.shape[1])[None], valid_mask=torch.ones_like(x,dtype=torch.bool))[0,-1]
        actual = self.engine.next_logits(ids)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.shape, (259,))
        self.model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            self.engine.next_logits(ids)

    def test_reject_malformed_prompts(self):
        for bad in ([], [1], [BOS, PAD], [BOS, BOS], [BOS, -1], [BOS, 259], [BOS, 1.0], [BOS, True], [float(BOS)], [BOS]+[65]*96):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.engine.generate_ids(bad, max_new_tokens=0)
        for bad in ("abc", b"abc", None, torch.tensor([BOS])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.engine.generate_ids(bad, max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "silent truncation"):
            self.engine.generate_chat([Message("user", "x"*1000)])

    def test_reject_bad_args_even_zero_budget(self):
        for kw in (dict(max_new_tokens=True), dict(max_new_tokens=-1), dict(seed=True), dict(seed=2**63), dict(seed=-1), dict(sampling=SamplingConfig(top_k=258))):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.engine.generate_ids([BOS], **kw)
        with self.assertRaises(TypeError):
            self.engine.generate_ids([BOS], sampling=None, max_new_tokens=0)

    def test_model_modes_restored_when_logits_fail(self):
        self.model.train()
        self.model.blocks[0].eval()
        modes = [m.training for m in self.model.modules()]
        for row in ({1:float("nan")}, {PAD:float("inf")}):
            with self.script([row]), self.assertRaisesRegex(ValueError, "finite"):
                self.engine.generate_ids([BOS])
            self.assertEqual([m.training for m in self.model.modules()], modes)
        with mock.patch.object(self.model,"forward",return_value=torch.zeros((1,1,1))), self.assertRaisesRegex(ValueError,"CPU"):
            self.engine.generate_ids([BOS])
        self.assertEqual([m.training for m in self.model.modules()], modes)
        with mock.patch.object(self.engine,"next_logits",return_value=torch.zeros((258,))), self.assertRaisesRegex(ValueError,"next_logits"):
            self.engine.generate_ids([BOS])
        self.assertEqual([m.training for m in self.model.modules()], modes)
        with mock.patch.object(self.engine,"next_logits",side_effect=RuntimeError("failed")), self.assertRaisesRegex(RuntimeError,"failed"):
            self.engine.generate_ids([BOS])
        self.assertEqual([m.training for m in self.model.modules()], modes)

    def test_binding_revalidated_and_frozen_only(self):
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
            self.engine.generate_ids([BOS], max_new_tokens=0)
        design = PackedDecoderLM(replace(self.cfg,binding_mode="design_only",tokenizer_sha256=None))
        with self.assertRaisesRegex(ValueError,"frozen"):
            InferenceEngine(design,self.tokenizer)
        left = ByteBPETokenizer().fit(["aa"],260,min_frequency=1)
        right = ByteBPETokenizer().fit(["bb"],260,min_frequency=1)
        left.save(self.path)
        cfg = replace(self.cfg, vocab_size=260, tokenizer_sha256=sha256(self.path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError,"mapping"):
            InferenceEngine(PackedDecoderLM(cfg),right,tokenizer_path=self.path)
