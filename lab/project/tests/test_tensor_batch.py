"""Tests of the CH03 batch tensors; they do not replace PyTorch with fake arrays."""
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise unittest.SkipTest("PyTorch not installed; CH03 tensor tests not executed") from exc
    raise

from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tensor_batch import (
    CH02_TOKENIZER_SHA256,
    CH02_VOCAB_SIZE,
    DEFAULT_TOKENIZER_PATH,
    IGNORE_INDEX,
    NextTokenBatch,
    collate_content_ids,
    load_frozen_tokenizer,
    make_next_token_batch,
    validate_batch,
)

PAD = ByteBPETokenizer.PAD_ID
BOS = ByteBPETokenizer.BOS_ID
EOS = ByteBPETokenizer.EOS_ID


class FrozenTokenizerTests(unittest.TestCase):
    def test_default_frozen_tokenizer_exact_hash_and_vocab(self):
        self.assertEqual(
            hashlib.sha256(DEFAULT_TOKENIZER_PATH.read_bytes()).hexdigest(),
            CH02_TOKENIZER_SHA256,
        )
        tok = load_frozen_tokenizer()
        self.assertEqual(tok.vocab_size, CH02_VOCAB_SIZE)
        self.assertEqual(len(tok.merges), CH02_VOCAB_SIZE - ByteBPETokenizer.BASE_VOCAB_SIZE)
        text = "\u0627\u0644\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u064e\u0651\u0629 😀"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_frozen_sha_rejects_even_valid_json_with_changed_bytes(self):
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "tokenizer.json"
            changed.write_bytes(DEFAULT_TOKENIZER_PATH.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_frozen_tokenizer(changed)

    def test_frozen_vocab_contract_rejects_wrong_expected_size(self):
        with self.assertRaisesRegex(ValueError, "vocabulary size mismatch"):
            load_frozen_tokenizer(expected_vocab_size=CH02_VOCAB_SIZE + 1)
        with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
            load_frozen_tokenizer(expected_sha256="not-a-sha256")

    def test_explicit_custom_artifact_contract(self):
        # there is no 768 assumption in the batch layer; this is a small tokenizer with an explicit contract.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "byte.json"
            custom = ByteBPETokenizer()
            custom.save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_frozen_tokenizer(
                path, expected_sha256=digest, expected_vocab_size=custom.vocab_size
            )
            batch = make_next_token_batch(loaded, ["a"], max_context=2)
        self.assertEqual(batch.vocab_size, 259)
        self.assertEqual(batch.input_ids.tolist(), [[BOS, 97]])


class NextTokenBatchTests(unittest.TestCase):
    def setUp(self):
        self.batch = collate_content_ids([[97, 98], [99], []], vocab_size=259, max_context=3)

    def test_exact_shift_alignment_and_right_padding(self):
        b = self.batch
        self.assertEqual(b.input_ids.tolist(), [[BOS, 97, 98], [BOS, 99, PAD], [BOS, PAD, PAD]])
        self.assertEqual(b.labels.tolist(), [[97, 98, EOS], [99, EOS, -100], [EOS, -100, -100]])
        self.assertEqual(b.valid_mask.tolist(), [[True, True, True], [True, True, False], [True, False, False]])
        self.assertEqual(b.lengths.tolist(), [3, 2, 1])
        self.assertEqual(b.input_ids.shape, (3, 3))
        self.assertEqual(b.labels.shape, (3, 3))
        self.assertEqual(b.valid_mask.shape, (3, 3))
        self.assertEqual(b.lengths.shape, (3,))
        self.assertEqual(b.input_ids.dtype, torch.long)
        self.assertEqual(b.labels.dtype, torch.long)
        self.assertEqual(b.lengths.dtype, torch.long)
        self.assertEqual(b.valid_mask.dtype, torch.bool)
        validate_batch(b, max_context=3)

    def test_empty_text_supervises_eos(self):
        b = make_next_token_batch(ByteBPETokenizer(), [""], max_context=1)
        self.assertEqual(b.input_ids.tolist(), [[BOS]])
        self.assertEqual(b.labels.tolist(), [[EOS]])
        self.assertEqual(b.valid_mask.tolist(), [[True]])
        self.assertEqual(b.lengths.tolist(), [1])

    def test_unicode_texts_recover_through_shifted_batch(self):
        tok = load_frozen_tokenizer()
        samples = ["\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651", "\u0623\u062d\u0628 \u0627\u0644\u0628\u0631\u0645\u062c\u0629\u064e 🚀", "", "A\nB\tC"]
        b = make_next_token_batch(tok, samples, max_context=128)
        for i, text in enumerate(samples):
            length = b.lengths[i].item()
            content = tok.encode(text)
            self.assertEqual(b.input_ids[i, :length].tolist(), [BOS, *content])
            self.assertEqual(b.labels[i, :length].tolist(), [*content, EOS])
            self.assertEqual(tok.decode(b.labels[i, :length - 1].tolist()), text)
        validate_batch(b)

    def test_exact_context_boundary_and_no_silent_truncation(self):
        tok = ByteBPETokenizer()
        valid = make_next_token_batch(tok, ["abc"], max_context=4)
        self.assertEqual(valid.input_ids.shape, (1, 4))
        with self.assertRaisesRegex(ValueError, "no truncation"):
            make_next_token_batch(tok, ["abc"], max_context=3)
        with self.assertRaisesRegex(ValueError, "exceeds max_context"):
            validate_batch(valid, max_context=3)

    def test_unknown_ids_specials_and_noninteger_inputs_rejected(self):
        for row in ([-1], [259], [True], [1.0], [PAD], [BOS], [EOS]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                collate_content_ids([row], vocab_size=259, max_context=2)
        with self.assertRaises(TypeError):
            collate_content_ids(["abc"], vocab_size=259, max_context=3)

    def test_empty_batch_and_invalid_configs(self):
        for cap in (0, -1, False, 1.5):
            with self.subTest(max_context=cap), self.assertRaises(ValueError):
                collate_content_ids([[]], vocab_size=259, max_context=cap)
        for vocab_size in (258, True, 259.0):
            with self.subTest(vocab_size=vocab_size), self.assertRaises(ValueError):
                collate_content_ids([[]], vocab_size=vocab_size, max_context=1)
        with self.assertRaises(ValueError):
            make_next_token_batch(ByteBPETokenizer(), [], max_context=1)
        with self.assertRaises(TypeError):
            make_next_token_batch(ByteBPETokenizer(), "one doc", max_context=10)

    def test_dtype_shape_contract_errors(self):
        b = self.batch
        for malformed in (
            replace(b, input_ids=b.input_ids.float()),
            replace(b, labels=b.labels.int()),
            replace(b, valid_mask=b.valid_mask.long()),
            replace(b, lengths=b.lengths.float()),
        ):
            with self.assertRaises(TypeError):
                validate_batch(malformed)
        for malformed in (
            replace(b, input_ids=b.input_ids.flatten()),
            replace(b, valid_mask=b.valid_mask[:, :-1]),
            replace(b, lengths=b.lengths.unsqueeze(1)),
        ):
            with self.assertRaises(ValueError):
                validate_batch(malformed)

    def test_mutations_rejected_unknown_ids_padding_and_eos(self):
        b = self.batch
        for field, position, invalid_value in (
            ("input_ids", (0, 1), 259),
            ("labels", (0, 0), 259),
            ("input_ids", (1, 2), 1),
            ("labels", (1, 2), EOS),
            ("labels", (1, 1), 1),
            ("labels", (0, 0), PAD),
            ("labels", (0, 0), BOS),
            ("labels", (0, 0), EOS),
            ("input_ids", (0, 1), EOS),
            ("input_ids", (0, 0), 97),
            ("labels", (0, 1), 99),
            ("labels", (0, 0), IGNORE_INDEX),
        ):
            with self.subTest(field=field, position=position, value=invalid_value):
                modified = getattr(b, field).clone()
                modified[position] = invalid_value
                with self.assertRaises(ValueError):
                    validate_batch(replace(b, **{field: modified}))

    def test_mask_lengths_and_device_contract(self):
        b = self.batch
        invalid_mask = b.valid_mask.clone()
        invalid_mask[0, 1] = False
        with self.assertRaisesRegex(ValueError, "valid_mask"):
            validate_batch(replace(b, valid_mask=invalid_mask))
        invalid_lengths = b.lengths.clone()
        invalid_lengths[2] = 0
        with self.assertRaisesRegex(ValueError, "length"):
            validate_batch(replace(b, lengths=invalid_lengths))
        # the meta device is available on CPU and checks the device contract without allocating a GPU or its data.
        with self.assertRaisesRegex(ValueError, "same device"):
            validate_batch(replace(b, labels=b.labels.to("meta")))

    def test_to_cpu_returns_valid_batch(self):
        b = self.batch.to("cpu")
        self.assertIsInstance(b, NextTokenBatch)
        for name in ("input_ids", "labels", "valid_mask", "lengths"):
            self.assertEqual(getattr(b, name).device.type, "cpu")
            self.assertTrue(torch.equal(getattr(b, name), getattr(self.batch, name)))
        self.assertEqual(b.vocab_size, self.batch.vocab_size)

    def test_collation_never_fits_tokenizer(self):
        tok = load_frozen_tokenizer()
        merges = tok.merges
        with patch.object(tok, "fit", side_effect=AssertionError("fit forbidden")):
            make_next_token_batch(tok, ["\u0646\u0635 \u062a\u062d\u0642\u0642 \u062c\u062f\u064a\u062f"], max_context=128)
        self.assertEqual(tok.merges, merges)


if __name__ == "__main__":
    unittest.main()
