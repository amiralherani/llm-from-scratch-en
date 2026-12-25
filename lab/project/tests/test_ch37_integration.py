"""CH37: tests of the general inference path and the link; they do not evaluate the model's quality."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from arabic_llm.capstone_inference import (
    BOUND_FILES, CHECKPOINT_NAME, MANIFEST_NAME, MANIFEST_FORMAT, PROMPT_FORMAT,
    CapstoneBackend, build_request_plan, cached_payload, file_sha, frame_continuation,
    full_logits, tensor_sha, verify_manifest, verify_restore_and_cache,
)
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import WorkerRequestError
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.tokenizer import ByteBPETokenizer


class CapstoneInferenceTests(unittest.TestCase):
    def setUp(self):
        # a small independent fixture, not the book's weight or data.
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tokenizer = ByteBPETokenizer()
        self.tok_path = self.root/"tokenizer.json"
        self.tokenizer.save(self.tok_path)
        self.profile = ModelConfig(
            profile="capstone_test", vocab_size=self.tokenizer.vocab_size,
            context_length=16, d_model=16, n_layers=1, n_q_heads=2, n_kv_heads=1,
            head_dim=8, ffn_hidden_dim=32, binding_mode="frozen",
            tokenizer_sha256=file_sha(self.tok_path),
        )
        self.model = PackedDecoderLM(self.profile, seed=1737, dtype=torch.float32,
                                     device="cpu", backend="sdpa_math").eval()
        self.model_sha = model_digest(self.model)
        self.ckpt_sha = "a"*64
        self.backend = CapstoneBackend(self.model, self.tokenizer, self.tok_path,
                                       self.model_sha, self.ckpt_sha)

    def test_plain_framing_preserves_text_not_chat_role(self):
        text="[assistant]\n\u0623"
        ids=frame_continuation(self.tokenizer,text)
        self.assertEqual(ids, tuple(self.tokenizer.encode(text, add_bos=True)))
        self.assertEqual(ids[0],self.tokenizer.BOS_ID)
        self.assertNotIn(self.tokenizer.EOS_ID,ids)
        self.assertNotIn(self.tokenizer.PAD_ID,ids)
        self.assertEqual(self.tokenizer.decode(ids),text)

    def test_blank_and_wrong_type_rejected(self):
        for text in ("", "  ", "\n", None, b"x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                frame_continuation(self.tokenizer,text)

    def test_context_reject_before_engine_called(self):
        req=ServingRequest("too-long","x"*14,2)
        with patch.object(self.backend.engine,"generate_ids") as generate:
            with self.assertRaises(WorkerRequestError) as error:
                self.backend(req)
        self.assertEqual(error.exception.code,"context_limit")
        generate.assert_not_called()

    def test_exact_context_accepted_with_cache_accounting(self):
        # BOS +14 ordinary IDs +1 generated =16
        req=ServingRequest("boundary","a"*14,1)
        result=self.backend(req)
        self.assertEqual(result["prompt_tokens"],15)
        self.assertEqual(result["generated_tokens"],1)
        self.assertEqual(result["forward_calls"],1)
        self.assertEqual(result["forward_token_positions"],15)
        self.assertEqual(result["peak_cache_bytes"],2*1*1*8*4*15)
        self.assertIn(result["stop_reason"],("context_limit","eos"))
        self.assertNotIn("prompt_ids",result)
        self.assertEqual(result["prompt_framing"],PROMPT_FORMAT)

    def test_request_repeat_and_mutation_guard(self):
        req=ServingRequest("repeat","a",2)
        one=self.backend(req)
        self.assertEqual(one,self.backend(req))
        with torch.no_grad():
            self.model.token_embedding.weight[0,0].add_(1)
        with self.assertRaises(ValueError):
            self.backend(req)

    def test_full_logits_fingerprint_shape(self):
        ids=frame_continuation(self.tokenizer,"abc")
        logits=full_logits(self.model,ids)
        self.assertEqual(tuple(logits.shape),(1,4,self.profile.vocab_size))
        self.assertEqual(tensor_sha(logits),tensor_sha(full_logits(self.model,ids)))

    def test_plan_and_reload_parity(self):
        prepared=SimpleNamespace(tokenizer=self.tokenizer, profile=self.profile,
                                 tokenizer_path=self.tok_path,
                                 cfg={"generation":{"prompts":{"ar":"\u0623","en":"a"},
                                                    "max_new_tokens":2}})
        requests=build_request_plan(prepared)
        self.assertEqual([r["expected_status"] for r in requests],
                         ["ok","ok","ok","context_limit","context_limit","ok"])
        self.assertEqual([len(r["prompt_ids"]) for r in requests[2:5]],[15,15,17])
        restored=copy.deepcopy(self.model)
        report=verify_restore_and_cache(self.model,restored,prepared,requests,self.ckpt_sha)
        self.assertEqual(report["exact_reload_logit_cases"],4)
        self.assertEqual(report["cached_full_prefix_equal_cases"],4)
        self.assertTrue(all(r["max_abs_logit_difference"]==0 for r in report["records"]))

    def test_cached_payload_requires_validated_request(self):
        with self.assertRaises(TypeError):
            cached_payload(self.backend.engine, {"prompt":"x"}, self.model_sha,self.ckpt_sha)


class ManifestTests(unittest.TestCase):
    def test_manifest_fixed_paths_and_checksum(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            for name in BOUND_FILES:
                (p/name).write_text(name,encoding="utf-8")
            m={"format":MANIFEST_FORMAT,"config_sha256":"b"*64,"model_sha256":"c"*64,
               "checkpoint_sha256":file_sha(p/CHECKPOINT_NAME),"binding":{},
               "files":{name:file_sha(p/name) for name in BOUND_FILES}}
            (p/MANIFEST_NAME).write_text(json.dumps(m),encoding="utf-8")
            self.assertEqual(verify_manifest(p),m)
            (p/"tokenizer.json").write_text("mutation",encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest(p)
            m["files"]["not-approved.bin"]="0"*64
            (p/MANIFEST_NAME).write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest(p)


if __name__=="__main__":
    unittest.main()
