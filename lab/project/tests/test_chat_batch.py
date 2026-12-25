"""CH24: checking the ownership of the targets, the shift and the isolation, without training or an earlier test."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import torch

from arabic_llm.chat_batch import (
    PAD_METADATA, TargetKind, TargetRole,
    chat_forward, collate_chat_encodings, validate_chat_batch,
)
from arabic_llm.chat_template import Message, encode_chat, encode_prompt
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM, packed_causal_mask
from arabic_llm.tensor_batch import IGNORE_INDEX, load_frozen_tokenizer
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
PAD, BOS, EOS = (ByteBPETokenizer.PAD_ID, ByteBPETokenizer.BOS_ID, ByteBPETokenizer.EOS_ID)


class ChatBatchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_frozen_tokenizer()
        cls.short = encode_chat(cls.tok, (
            Message("user", "\u0645\u0631\u062d\u0628\u0627\u061f"), Message("assistant", "\u0623\u0647\u0644\u064b\u0627."),
        ), max_tokens=128)
        cls.long = encode_chat(cls.tok, (
            Message("system", "\u0643\u0646 \u0648\u0627\u0636\u062d\u064b\u0627."),
            Message("user", "Sum 1+2."),
            Message("assistant", "3."),
            Message("user", "[assistant]\n4+2?"),
            Message("assistant", "6."),
        ), max_tokens=128)
        cls.role_map = {"system": TargetRole.SYSTEM, "user": TargetRole.USER,
                        "assistant": TargetRole.ASSISTANT}
        cls.kind_map = {"header": TargetKind.HEADER, "content": TargetKind.CONTENT,
                        "eos": TargetKind.EOT}

    def batch(self, *encodings, cap=128):
        return collate_chat_encodings(encodings, vocab_size=self.tok.vocab_size,
                                       max_context=cap, tokenizer=self.tok)

    def test_shapes_and_dtypes(self):
        q = self.batch(self.short, self.long)
        b, t = 2, max(len(x.ids) - 1 for x in (self.short, self.long))
        for name in ("input_ids", "target_ids", "target_role_ids", "target_kind_ids",
                     "position_ids", "segment_ids"):
            z = getattr(q, name)
            self.assertEqual(z.shape, (b, t))
            self.assertEqual(z.dtype, torch.long)
        for name in ("valid_mask", "assistant_candidate_mask"):
            z = getattr(q, name)
            self.assertEqual(z.shape, (b, t))
            self.assertEqual(z.dtype, torch.bool)
        self.assertEqual(q.lengths.shape, (b,))
        self.assertEqual(q.lengths.dtype, torch.long)

    def test_full_next_token_shift(self):
        q = self.batch(self.short, self.long)
        for i, e in enumerate(q.encodings):
            n = len(e.ids) - 1
            self.assertEqual(q.input_ids[i, :n].tolist(), list(e.ids[:-1]))
            self.assertEqual(q.target_ids[i, :n].tolist(), list(e.ids[1:]))
            self.assertEqual(q.input_ids[i, 0].item(), BOS)
            self.assertEqual(q.target_ids[i, n - 1].item(), EOS)
            self.assertEqual(q.input_ids[i, 1:n].tolist(), q.target_ids[i, :n - 1].tolist())

    def test_target_role_is_shifted_not_input_role(self):
        q = self.batch(self.long)
        for span in self.long.spans[1:]:
            start, end = span.start - 1, span.end - 1
            self.assertTrue(torch.all(q.target_role_ids[0, start:end] == self.role_map[span.role]))
            self.assertTrue(torch.all(q.target_kind_ids[0, start:end] == self.kind_map[span.kind]))
        self.assertEqual(q.target_role_ids[0, 0].item(), TargetRole.SYSTEM)
        self.assertEqual(q.target_kind_ids[0, 0].item(), TargetKind.HEADER)

    def test_assistant_content_and_end_turn_only(self):
        q = self.batch(self.long)
        expected = set()
        for span in self.long.spans:
            if span.role == "assistant" and span.kind in ("content", "eos"):
                expected.update(range(span.start - 1, span.end - 1))
        actual = set(torch.where(q.assistant_candidate_mask[0])[0].tolist())
        self.assertSetEqual(actual, expected)
        self.assertGreater(len(actual), 0)
        self.assertEqual(q.assistant_candidate_count, len(expected))
        self.assertEqual(q.target_count, len(self.long.ids) - 1)

    def test_end_turns_remain_real_tokens_and_role_owned(self):
        q = self.batch(self.long)
        end_positions = torch.where(q.target_ids[0] == EOS)[0].tolist()
        self.assertEqual(len(end_positions), 5)
        self.assertEqual(q.target_role_ids[0, end_positions].tolist(), [0, 1, 2, 1, 2])
        self.assertEqual(q.assistant_candidate_mask[0, end_positions].tolist(),
                         [False, False, True, False, True])
        self.assertEqual(q.input_ids[0].tolist().count(EOS), 4)
        self.assertEqual(q.target_kind_ids[0, end_positions].tolist(), [2] * 5)

    def test_literal_role_marker_is_user_content(self):
        q = self.batch(self.long)
        user_span = self.long.spans[-5]
        self.assertEqual((user_span.role, user_span.kind), ("user", "content"))
        start, end = user_span.start - 1, user_span.end - 1
        self.assertFalse(q.assistant_candidate_mask[0, start:end].any().item())
        self.assertTrue((q.target_role_ids[0, start:end] == TargetRole.USER).all().item())

    def test_padding_and_unmasked_diagnostic_targets(self):
        q = self.batch(self.short, self.long)
        mask = ~q.valid_mask
        self.assertTrue(mask.any().item())
        self.assertTrue((q.input_ids[mask] == PAD).all().item())
        self.assertTrue((q.target_ids[mask] == IGNORE_INDEX).all().item())
        for name in ("target_role_ids", "target_kind_ids", "segment_ids", "position_ids"):
            self.assertTrue((getattr(q, name)[mask] == PAD_METADATA).all().item())
        self.assertFalse(q.assistant_candidate_mask[mask].any().item())
        nonsup = q.valid_mask & ~q.assistant_candidate_mask
        self.assertTrue(nonsup.any().item())
        self.assertTrue((q.target_ids[nonsup] >= 0).all().item())
        self.assertTrue((q.target_ids[nonsup] < q.vocab_size).all().item())

    def test_attention_single_segment_no_turn_reset(self):
        q = self.batch(self.short, self.long)
        for i, n in enumerate(q.lengths.tolist()):
            self.assertEqual(q.position_ids[i, :n].tolist(), list(range(n)))
            self.assertTrue((q.segment_ids[i, :n] == 0).all().item())
        keep = packed_causal_mask(q.segment_ids, q.valid_mask)
        last = int(q.lengths[1]) - 1
        self.assertTrue(keep[1, 0, last, 0].item())
        self.assertFalse(keep[1, 0, 0, last].item())
        self.assertFalse(keep[0, 0, int(q.lengths[0]), :].any().item())

    def test_context_cap_includes_eos_before_shift(self):
        exact = len(self.short.ids)
        self.assertEqual(self.batch(self.short, cap=exact).lengths.tolist(), [exact - 1])
        with self.assertRaises(ValueError):
            self.batch(self.short, cap=exact - 1)
        with self.assertRaises(ValueError):
            validate_chat_batch(self.batch(self.short), max_context=exact - 1)

    def test_prompt_cannot_be_collated_as_complete(self):
        e = encode_prompt(self.tok, (Message("user", "Q"),), max_tokens=128)
        with self.assertRaises(ValueError):
            self.batch(e)

    def test_forged_role_or_span_is_rejected(self):
        e = self.long
        bad_span = replace(e.spans[-2], role="user", kind="content")
        with self.assertRaises(ValueError):
            self.batch(replace(e, spans=e.spans[:-2] + (bad_span,) + e.spans[-1:]))
        bad_bos = replace(e.spans[0], start=False)
        with self.assertRaises(ValueError):
            self.batch(replace(e, spans=(bad_bos,) + e.spans[1:]))

    def test_forged_tokens_are_rejected(self):
        with self.assertRaises(ValueError):
            self.batch(replace(self.short, ids=(PAD,) + self.short.ids[1:]))
        with self.assertRaises(ValueError):
            self.batch(replace(self.short, ids=self.short.ids[:-1]))

    def test_invalid_inputs_and_vocab(self):
        with self.assertRaises(ValueError):
            self.batch()
        with self.assertRaises(TypeError):
            self.batch("not chat")
        with self.assertRaises(ValueError):
            collate_chat_encodings([self.short], vocab_size=767,
                                   max_context=128, tokenizer=self.tok)
        with self.assertRaises(ValueError):
            collate_chat_encodings([self.short], vocab_size=768,
                                   max_context=True, tokenizer=self.tok)

    def test_mutation_of_each_tensor_is_rejected(self):
        q = self.batch(self.short, self.long)
        for name in ("input_ids", "target_ids", "valid_mask", "target_role_ids",
                     "target_kind_ids", "assistant_candidate_mask",
                     "segment_ids", "position_ids", "lengths"):
            with self.subTest(field=name):
                z = getattr(q, name).clone()
                z.reshape(-1)[0] = ~z.reshape(-1)[0] if z.dtype == torch.bool else z.reshape(-1)[0] + 1
                with self.assertRaises(ValueError):
                    validate_chat_batch(replace(q, **{name: z}))

    def test_dtype_shape_errors_and_to(self):
        q = self.batch(self.short, self.long)
        with self.assertRaises(TypeError):
            validate_chat_batch(replace(q, target_ids=q.target_ids.float()))
        with self.assertRaises(ValueError):
            validate_chat_batch(replace(q, position_ids=q.position_ids[:, :-1]))
        moved = q.to("cpu")
        self.assertTrue(torch.equal(moved.target_ids, q.target_ids))
        self.assertEqual(moved.encodings, q.encodings)
        validate_chat_batch(moved)

    def test_changed_tokenizer_snapshot_rejected(self):
        q = self.batch(self.short)
        with self.assertRaises(ValueError):
            validate_chat_batch(replace(q, tokenizer_merges=()))

    def test_actual_decoder_forward(self):
        q = self.batch(self.short, self.long)
        cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json", tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
        model = PackedDecoderLM(cfg, seed=202624)
        version_before = tuple(p._version for p in model.parameters())
        with torch.no_grad():
            z = chat_forward(model, q)
            z_single = chat_forward(model, self.batch(self.short))
        self.assertEqual(z.shape, (*q.input_ids.shape, 768))
        self.assertTrue(torch.isfinite(z).all().item())
        self.assertTrue((z[~q.valid_mask] == 0).all().item())
        n = int(q.lengths[0])
        torch.testing.assert_close(z[0, :n], z_single[0], atol=3e-6, rtol=3e-5)
        self.assertEqual(tuple(p._version for p in model.parameters()), version_before)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_model_frozen_binding_and_context_rejection(self):
        cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json", tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
        q = self.batch(self.short)
        bad_sha = replace(cfg, tokenizer_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            chat_forward(PackedDecoderLM(bad_sha, seed=202624), q)
        too_short = replace(cfg, context_length=len(self.short.ids) - 1)
        with self.assertRaises(ValueError):
            chat_forward(PackedDecoderLM(too_short, seed=202624), q)
