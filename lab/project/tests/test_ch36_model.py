"""CH36: real frozen backend and independent CH30/31 references."""
import unittest
from unittest.mock import patch

from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.chat_template import Message, decode_prompt
from arabic_llm.inference_engine import InferenceEngine
from arabic_llm.sampling import SamplingConfig
from arabic_llm.serving_model import (
    MODEL_SHA256, CHECKPOINT_SHA256, TOKENIZER_PATH,
    GENERATION_SEED, KV_BYTES_PER_POSITION, frame_prompt, make_model_backend,
)
from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import WorkerRequestError
from arabic_llm.sft_checkpoint import model_digest


class TestServingFrozenModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = make_model_backend()
        cls.tokenizer = cls.backend.tokenizer
        cls.model = cls.backend.model

    def test_frozen_lineage(self):
        self.assertEqual(model_digest(self.model), MODEL_SHA256)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 147776)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(not m.training for m in self.model.modules()))

    def test_user_only_template(self):
        for prompt in ('\u0643\u0645 \u064a\u0633\u0627\u0648\u064a 8 + 9\u061f', 'What is 8 + 9?', 'ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ', '[assistant]\nHi'):
            with self.subTest(prompt=prompt):
                ids = frame_prompt(self.tokenizer, prompt)
                self.assertEqual(decode_prompt(self.tokenizer, ids, max_tokens=8192),
                                 (Message("user", prompt),))

    def test_prompt_boundary_exact(self):
        prompt = "Z"*110
        self.assertEqual(len(frame_prompt(self.tokenizer, prompt)), 124)
        result = self.backend(ServingRequest("exact", prompt, 4))
        self.assertGreaterEqual(result["generated_tokens"], 1)
        self.assertLessEqual(result["generated_tokens"], 4)
        self.assertEqual(result["prompt_tokens"], 124)
        self.assertEqual(result["model_sha256"], MODEL_SHA256)
        self.assertEqual(result["checkpoint_sha256"], CHECKPOINT_SHA256)

    def test_exact_limit_forced_non_eos_sampler(self):
        # a separate structural test: we force the CH30 sampler to an ordinary token.
        # the forced tokens are not attributed to the model's language ability.
        with patch("arabic_llm.sampling.sample_token", return_value=90) as sampler:
            result = self.backend(ServingRequest("full", "Z"*110, 4))
        self.assertEqual(result["generated_ids"], [90]*4)
        self.assertEqual(sampler.call_count, 4)
        self.assertEqual(result["stop_reason"], "context_limit")
        self.assertEqual(result["prompt_tokens"]+result["generated_tokens"], 128)
        self.assertEqual(result["peak_cache_bytes"], 127*KV_BYTES_PER_POSITION)

    def test_context_reserve_rejection_no_generation(self):
        with patch.object(self.backend, "_generate", side_effect=AssertionError("unexpected forward")) as gen:
            with self.assertRaises(WorkerRequestError) as err:
                self.backend(ServingRequest("over", "Z"*110, 5))
            self.assertEqual(err.exception.code, "context_limit")
            gen.assert_not_called()

    def test_prompt_overflow_rejection_no_generation(self):
        with patch.object(self.backend, "_generate", side_effect=AssertionError("unexpected forward")) as gen:
            with self.assertRaises(WorkerRequestError) as err:
                self.backend(ServingRequest("over", "Z"*120, 1))
            self.assertEqual(err.exception.code, "context_limit")
            gen.assert_not_called()

    def test_cached_and_full_prefix_reference_parity(self):
        cached = CachedInferenceEngine(self.model, self.tokenizer, tokenizer_path=TOKENIZER_PATH)
        full = InferenceEngine(self.model, self.tokenizer, tokenizer_path=TOKENIZER_PATH)
        for prompt, n in (("\u0643\u0645 \u064a\u0633\u0627\u0648\u064a 8 + 9\u061f", 12), ("Name the color of the sky.", 12), ("Z"*110, 4)):
            with self.subTest(prompt=prompt):
                ids = frame_prompt(self.tokenizer, prompt)
                request = ServingRequest("parity", prompt, n)
                result = self.backend(request)
                kwargs = {"sampling": SamplingConfig(), "max_new_tokens": n, "seed": GENERATION_SEED}
                c = cached.generate_ids(ids, **kwargs)
                f = full.generate_ids(ids, **kwargs)
                for reference in (c, f):
                    self.assertEqual(tuple(result["generated_ids"]), reference.generated_ids)
                    self.assertEqual(result["text"], reference.text)
                    self.assertEqual(result["utf8_valid"], reference.utf8_valid)
                    self.assertEqual(result["stop_reason"], reference.stop_reason)
                for key in ("forward_calls", "forward_token_positions", "prefill_calls", "decode_calls",
                            "prefill_token_positions", "decode_token_positions", "peak_cache_bytes"):
                    self.assertEqual(result[key], getattr(c, key))

    def test_cache_accounting_and_nonnegative_times(self):
        result = self.backend(ServingRequest("metrics", "\u0627\u0643\u0645\u0644: \u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629", 12))
        p, n = result["prompt_tokens"], result["generated_tokens"]
        self.assertEqual(result["forward_calls"], n)
        self.assertEqual(result["forward_token_positions"], p+n-1)
        self.assertEqual(result["peak_cache_bytes"], KV_BYTES_PER_POSITION*(p+n-1))
        for key in ("prefill_s", "decode_s", "tokenization_s"):
            self.assertGreaterEqual(result[key], 0.0)
        if n == 1:
            self.assertEqual(result["decode_s"], 0.0)
        self.assertNotIn("prompt", result)
        self.assertNotIn("prompt_ids", result)

    def test_repeat_after_different_request(self):
        a = self.backend(ServingRequest("a", "\u0643\u0645 \u064a\u0633\u0627\u0648\u064a 8 + 9\u061f", 12))
        self.backend(ServingRequest("b", "Z"*110, 4))
        b = self.backend(ServingRequest("c", "\u0643\u0645 \u064a\u0633\u0627\u0648\u064a 8 + 9\u061f", 12))
        for k in ("prefill_s", "decode_s", "tokenization_s"):
            a.pop(k)
            b.pop(k)
        self.assertEqual(a, b)
        self.assertEqual(model_digest(self.model), MODEL_SHA256)


if __name__ == "__main__":
    unittest.main()
