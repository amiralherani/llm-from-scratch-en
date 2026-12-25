"""CH22: decoding tests for the real model and for logits known in advance."""
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from arabic_llm.model_config import ModelConfig
from arabic_llm.modern_decoder import ModernDecoderLM
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.packed_generation import GenerationResult, generate_packed
from arabic_llm.tokenizer import ByteBPETokenizer

PAD, BOS, EOS = 256, 257, 258


def config(*, context=12, vocab=259):
    return ModelConfig(
        profile="generation_test", vocab_size=vocab, context_length=context,
        d_model=8, n_layers=1, n_q_heads=2, n_kv_heads=1,
        head_dim=4, ffn_hidden_dim=16, binding_mode="design_only",
    )


class PackedGenerationTests(TestCase):
    def setUp(self):
        self.tokenizer = ByteBPETokenizer()
        self.model = PackedDecoderLM(config(), dtype=torch.float32)

    def run_model(self, prompt="", **kwargs):
        return generate_packed(self.model, self.tokenizer, prompt, **kwargs)

    def scripted(self, rows):
        """We return known scores for the last position while tracking the real model's interface."""
        steps = iter(rows)
        vocab = self.model.config.vocab_size
        dtype = self.model.token_embedding.weight.dtype

        def forward(x, **kwargs):
            out = torch.zeros((*x.shape, vocab), dtype=dtype)
            row = next(steps)
            if isinstance(row, int):
                row = {row: 100.0}
            for token, value in row.items():
                out[0, -1, token] = value
            return out
        return mock.patch.object(self.model, "forward", side_effect=forward)

    def test_actual_model_reference_output(self):
        actual = self.run_model("A", max_new_tokens=2)
        self.assertIsInstance(actual, GenerationResult)
        self.assertEqual(actual.prompt_ids, (BOS, 65))
        self.assertEqual(actual.ids, actual.prompt_ids + actual.generated_ids)
        self.assertLessEqual(len(actual.generated_ids), 2)

    def test_greedy_matches_independent_modern_model(self):
        # CH16: the single segment is equivalent to the unpacked causal model.
        modern = ModernDecoderLM(self.model.config, dtype=torch.float32)
        modern.load_state_dict(self.model.state_dict(), strict=True)
        ids = [BOS, 65]
        with torch.no_grad():
            for _ in range(4):
                row = modern(torch.tensor([ids]))[0, -1].clone()
                row[[PAD, BOS]] = -torch.inf
                ids.append(int(row.argmax().item()))
                if ids[-1] == EOS:
                    break
        self.assertEqual(self.run_model("A", max_new_tokens=4).ids, tuple(ids))

    def test_actual_fp64_model(self):
        model = PackedDecoderLM(config(), dtype=torch.float64)
        answer = generate_packed(model, self.tokenizer, "B", max_new_tokens=2)
        self.assertEqual(answer.prompt_ids, (BOS, 66))

    def test_actual_low_precision_models(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                model = PackedDecoderLM(config(), dtype=dtype)
                answer = generate_packed(model, self.tokenizer, "", max_new_tokens=1)
                self.assertEqual(len(answer.generated_ids), 1)

    def test_empty_prompt(self):
        with self.scripted([65]):
            self.assertEqual(self.run_model("", max_new_tokens=1).ids, (BOS, 65))

    def test_causal_packed_layout(self):
        with self.scripted([65, 66, 67]) as f:
            ans = self.run_model("Z", max_new_tokens=3)
        self.assertEqual(ans.ids, (BOS, 90, 65, 66, 67))
        self.assertEqual(f.call_count, 3)
        for t, call in enumerate(f.call_args_list, start=2):
            (x,) = call.args
            self.assertEqual(x.tolist(), [list(ans.ids[:t])])
            self.assertEqual(x.dtype, torch.long)
            self.assertEqual(call.kwargs["segment_ids"].tolist(), [[0] * t])
            self.assertEqual(call.kwargs["position_ids"].tolist(), [list(range(t))])
            self.assertEqual(call.kwargs["valid_mask"].tolist(), [[True] * t])
            self.assertEqual(call.kwargs["valid_mask"].dtype, torch.bool)

    def test_no_pad_or_bos_even_as_top_logit(self):
        with self.scripted([{PAD: 100, BOS: 99, 65: 20}]):
            self.assertEqual(self.run_model(max_new_tokens=1).generated_ids, (65,))
        with self.scripted([{PAD: 100, BOS: 99, 65: 20}]):
            self.assertEqual(self.run_model(max_new_tokens=1, temperature=1, top_k=1).generated_ids, (65,))

    def test_eos_ends_without_extra_forward(self):
        with self.scripted([65, EOS, 66]) as f:
            ans = self.run_model(max_new_tokens=5)
        self.assertEqual(f.call_count, 2)
        self.assertEqual(ans.generated_ids, (65, EOS))
        self.assertEqual(ans.text, "A")
        self.assertEqual(ans.stop_reason, "eos")

    def test_eos_at_final_context(self):
        with self.scripted([EOS]):
            ans = self.run_model("x" * 10, max_new_tokens=7)
        self.assertEqual(len(ans.ids), 12)
        self.assertEqual(ans.stop_reason, "eos")

    def test_context_limit(self):
        with self.scripted([65, 66]) as f:
            ans = self.run_model("x" * 9, max_new_tokens=32)
        self.assertEqual(f.call_count, 2)
        self.assertEqual(ans.text, "AB")
        self.assertEqual(ans.stop_reason, "context_limit")
        self.assertEqual(len(ans.ids), 12)

    def test_exact_context_without_forward(self):
        with self.scripted([]) as f:
            ans = self.run_model("x" * 11, max_new_tokens=5)
        self.assertEqual(f.call_count, 0)
        self.assertEqual(ans.generated_ids, ())
        self.assertEqual(ans.stop_reason, "context_limit")

    def test_prompt_exceeds_context(self):
        with self.scripted([]) as f, self.assertRaisesRegex(ValueError, "exceeds context_length"):
            self.run_model("x" * 12, max_new_tokens=0)
        self.assertEqual(f.call_count, 0)

    def test_zero_new_tokens(self):
        with self.scripted([]) as f:
            ans = self.run_model("Bonjour", max_new_tokens=0)
        self.assertEqual(f.call_count, 0)
        self.assertEqual(ans.text, "")
        self.assertEqual(ans.full_text, "Bonjour")
        self.assertEqual(ans.stop_reason, "max_new_tokens")
        self.assertTrue(ans.utf8_valid and ans.full_utf8_valid)

    def test_budget_stop(self):
        with self.scripted([65]):
            ans = self.run_model(max_new_tokens=1)
        self.assertEqual(ans.stop_reason, "max_new_tokens")

    def test_greedy_ties_use_smallest_id(self):
        with self.scripted([{66: 1, 65: 1}]):
            self.assertEqual(self.run_model(max_new_tokens=1).generated_ids, (65,))

    def test_top_k_boundary_tie(self):
        with self.scripted([{66: 1, 65: 1}]):
            self.assertEqual(self.run_model(max_new_tokens=1, temperature=1.2, top_k=1).generated_ids, (65,))

    def test_seeded_sampling_local_rng(self):
        # the same scores and the same seed; the global torch generator is not used.
        state = torch.random.get_rng_state().clone()
        rows = [{65: 2, 66: 2, 67: 2}] * 6
        with self.scripted(rows):
            a = self.run_model(max_new_tokens=6, temperature=0.8, top_k=3, seed=42)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        with self.scripted(rows):
            b = self.run_model(max_new_tokens=6, temperature=0.8, top_k=3, seed=42)
        self.assertEqual(a, b)
        self.assertTrue(set(a.generated_ids) <= {65, 66, 67})
        # an independent local torch reference with known probabilities and a stable sort within V.
        rng = torch.Generator(device="cpu").manual_seed(42)
        probs = torch.zeros(259, dtype=torch.float64)
        probs[65:68] = 1.0 / 3
        expected = tuple(int(torch.multinomial(probs, 1, generator=rng).item())
                         for _ in range(6))
        self.assertEqual(a.generated_ids, expected)
        with self.scripted(rows):
            self.run_model(max_new_tokens=6, temperature=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    def test_actual_sampling_reproducible_with_unmodified_global_rng(self):
        before = torch.random.get_rng_state().clone()
        one = self.run_model("\u0623", max_new_tokens=5, temperature=0.8, top_k=12, seed=19)
        two = self.run_model("\u0623", max_new_tokens=5, temperature=0.8, top_k=12, seed=19)
        self.assertEqual(one, two)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_forward_runs_in_inference_eval_mode(self):
        forward = self.model.forward
        def guarded(*args, **kwargs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(any(module.training for module in self.model.modules()))
            return forward(*args, **kwargs)
        with mock.patch.object(self.model, "forward", side_effect=guarded):
            self.run_model("A", max_new_tokens=1)
        self.assertTrue(self.model.training)

    def test_tiny_positive_temperature_stable(self):
        with self.scripted([{65: 1e10, 66: -1e10}]):
            ans = self.run_model(max_new_tokens=1, temperature=5e-324)
        self.assertEqual(ans.generated_ids, (65,))

    def test_unicode_roundtrip(self):
        # UTF-8 is decoded once for the whole sequence (each token may be half a character).
        raw = "\u0623🙂".encode("utf-8")
        with self.scripted(list(raw)):
            ans = self.run_model("\u0628", max_new_tokens=len(raw))
        self.assertEqual(ans.generated_ids, tuple(raw))
        self.assertEqual(ans.text, "\u0623🙂")
        self.assertEqual(ans.full_text, "\u0628\u0623🙂")
        self.assertTrue(ans.utf8_valid and ans.full_utf8_valid)

    def test_truncated_unicode_marks_loss(self):
        with self.scripted([0xD8, EOS]):
            ans = self.run_model("\u0636", max_new_tokens=2)
        self.assertEqual(ans.generated_ids, (0xD8, EOS))
        self.assertEqual(ans.text, "\ufffd")
        self.assertEqual(ans.full_text, "\u0636\ufffd")
        self.assertFalse(ans.utf8_valid or ans.full_utf8_valid)

    def test_genuine_replacement_character_is_valid(self):
        with self.scripted([0xEF, 0xBF, 0xBD]):
            ans = self.run_model(max_new_tokens=3)
        self.assertEqual(ans.text, "\ufffd")
        self.assertTrue(ans.utf8_valid and ans.full_utf8_valid)

    def test_bad_prompt_type_or_surrogate(self):
        for prompt in (None, [65], b"hi", 123):
            with self.subTest(prompt=prompt), self.assertRaises(TypeError):
                self.run_model(prompt)
        with self.assertRaises(UnicodeEncodeError):
            self.run_model("\ud800")

    def test_bad_max_new_tokens(self):
        for n in (-1, True, 3.0, "3"):
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.run_model(max_new_tokens=n)

    def test_bad_temperature(self):
        for temp in (-1, float("inf"), float("nan"), 10**400):
            with self.subTest(temp=repr(temp)[:20]), self.assertRaises(ValueError):
                self.run_model(temperature=temp)
        for temp in (True, "0.4", None):
            with self.subTest(temp=temp), self.assertRaises(TypeError):
                self.run_model(temperature=temp)

    def test_bad_top_k(self):
        for k in (0, -1, 258, False, "2", 2.0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.run_model(top_k=k)

    def test_bad_seeds(self):
        for seed in (-1, 2**63, 1.0, True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.run_model(seed=seed)

    def test_wrong_model_or_tokenizer_types(self):
        with self.assertRaises(TypeError):
            generate_packed(ModernDecoderLM(config()), self.tokenizer, "")
        with self.assertRaises(TypeError):
            generate_packed(self.model, 123, "")

    def test_vocab_mismatch_and_special_ids(self):
        other = ByteBPETokenizer().fit(["aa"], 260, min_frequency=1)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            generate_packed(self.model, other, "")
        changed = ByteBPETokenizer()
        changed.BOS_ID = 255
        with self.assertRaisesRegex(ValueError, "special"):
            generate_packed(self.model, changed, "")

    def test_design_only_rejects_binding_path(self):
        with self.assertRaisesRegex(ValueError, "design_only"):
            self.run_model(tokenizer_path="some.json")

    def test_frozen_mapping_checked_with_or_without_path(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            t = ByteBPETokenizer().fit(["aa"], 260, min_frequency=1)
            t.save(path)
            bound_cfg = replace(config(vocab=260), binding_mode="frozen",
                                tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            model = PackedDecoderLM(bound_cfg)
            self.assertEqual(generate_packed(model, t, "aa", max_new_tokens=0).prompt_ids,
                             (BOS, 259))
            self.assertEqual(generate_packed(model, t, "aa", max_new_tokens=0,
                                             tokenizer_path=path).prompt_ids, (BOS, 259))
            other = ByteBPETokenizer().fit(["bb"], 260, min_frequency=1)
            self.assertEqual(other.vocab_size, t.vocab_size)
            with self.assertRaisesRegex(ValueError, "mapping differs"):
                generate_packed(model, other, "aa", tokenizer_path=path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                generate_packed(model, other, "aa")
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                generate_packed(model, t, "aa", tokenizer_path=path)

    def test_frozen_noncanonical_artifact_supported_with_path(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            self.tokenizer.save(path)
            path.write_bytes(path.read_bytes() + b"\n")
            bound_cfg = replace(config(), binding_mode="frozen",
                                tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            model = PackedDecoderLM(bound_cfg)
            self.assertEqual(generate_packed(model, self.tokenizer, "", tokenizer_path=path,
                                             max_new_tokens=0).prompt_ids, (BOS,))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                generate_packed(model, self.tokenizer, "", max_new_tokens=0)

    def test_mixed_parameter_dtype_rejected_even_without_forward(self):
        self.model.final_norm.weight.data = self.model.final_norm.weight.data.double()
        with self.assertRaisesRegex(ValueError, "homogeneous"):
            self.run_model(max_new_tokens=0)

    def test_meta_model_rejected(self):
        self.model.to("meta")
        with self.assertRaisesRegex(ValueError, "CPU"):
            self.run_model(max_new_tokens=0)

    def test_wrong_logit_shape_dtype_and_nonfinite(self):
        for bad in (torch.zeros(259), torch.zeros((1, 1, 258)), torch.zeros((1, 1, 259), dtype=torch.float64)):
            with self.subTest(bad=bad.shape, dtype=bad.dtype):
                with mock.patch.object(self.model, "forward", return_value=bad), self.assertRaisesRegex(ValueError, "logits"):
                    self.run_model(max_new_tokens=1)
        with self.scripted([{BOS: float("nan")}]), self.assertRaisesRegex(ValueError, "finite"):
            self.run_model(max_new_tokens=1)

    def test_preserves_each_module_mode_even_on_failure(self):
        self.model.train()
        self.model.blocks[0].eval()
        flags = [module.training for module in self.model.modules()]
        with self.scripted([65]):
            self.run_model(max_new_tokens=1)
        self.assertEqual([module.training for module in self.model.modules()], flags)
        with mock.patch.object(self.model, "forward", side_effect=RuntimeError("forced")):
            with self.assertRaisesRegex(RuntimeError, "forced"):
                self.run_model(max_new_tokens=1)
        self.assertEqual([module.training for module in self.model.modules()], flags)

    def test_no_grad_or_parameter_mutations(self):
        self.model.train()
        self.model.token_embedding.weight.grad = torch.ones_like(self.model.token_embedding.weight)
        weight = self.model.token_embedding.weight.detach().clone()
        grad = self.model.token_embedding.weight.grad.clone()
        flags = [p.requires_grad for p in self.model.parameters()]
        self.run_model(max_new_tokens=2)
        self.assertTrue(torch.equal(weight, self.model.token_embedding.weight))
        self.assertTrue(torch.equal(grad, self.model.token_embedding.weight.grad))
        self.assertEqual(flags, [p.requires_grad for p in self.model.parameters()])
