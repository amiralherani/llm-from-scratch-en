"""CH04: checking the architecture's configuration and the vocabulary link without running a network or PyTorch."""

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from arabic_llm.model_config import ModelConfig, load_model_config
from arabic_llm.tokenizer import ByteBPETokenizer


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "configs" / "model"
TOKENIZER = ROOT / "artifacts" / "tokenizer_ch02.json"
CH02_SHA256 = "0da3c56f7b1f6990a00a3b5a0eb016caaca6052ccf47f273b4f6a087be7308a1"


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.tiny = ModelConfig.from_json(PROFILES / "tiny_frozen.json")
        self.planned = ModelConfig.from_json(PROFILES / "reference_planned.json")

    def test_actual_profiles_and_snapshot(self):
        self.assertEqual(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(), CH02_SHA256)
        self.assertEqual(ByteBPETokenizer.load(TOKENIZER).vocab_size, 768)
        tiny = load_model_config(PROFILES / "tiny_frozen.json", tokenizer_path=TOKENIZER)
        reference = load_model_config(PROFILES / "reference_frozen.json", tokenizer_path=TOKENIZER)
        planned = load_model_config(PROFILES / "reference_planned.json")
        self.assertEqual(
            (tiny.vocab_size, tiny.d_model, tiny.n_layers, tiny.context_length,
             tiny.n_q_heads, tiny.n_kv_heads, tiny.head_dim, tiny.ffn_hidden_dim),
            (768, 64, 2, 128, 4, 2, 16, 192),
        )
        self.assertEqual(
            (reference.vocab_size, reference.d_model, reference.n_layers, reference.context_length,
             reference.n_q_heads, reference.n_kv_heads, reference.head_dim, reference.ffn_hidden_dim),
            (768, 384, 8, 1024, 6, 2, 64, 1024),
        )
        self.assertEqual(reference.tokenizer_sha256, CH02_SHA256)
        self.assertEqual(tiny.tokenizer_sha256, CH02_SHA256)
        self.assertEqual(planned.vocab_size, 8192)
        self.assertIsNone(planned.tokenizer_sha256)
        self.assertEqual(planned.binding_mode, "design_only")
        self.assertEqual(
            tiny.validate_tokenizer(TOKENIZER).encode("\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629"),
            ByteBPETokenizer.load(TOKENIZER).encode("\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629"),
        )
        reference_dict, planned_dict = reference.to_dict(), planned.to_dict()
        different_fields = {
            key for key in reference_dict if reference_dict[key] != planned_dict[key]
        }
        self.assertEqual(
            different_fields,
            {"profile", "vocab_size", "binding_mode", "tokenizer_sha256"},
        )

    def test_immutable_and_dict_roundtrip(self):
        restored = ModelConfig.from_dict(self.tiny.to_dict())
        self.assertEqual(restored, self.tiny)
        with self.assertRaises(FrozenInstanceError):
            self.tiny.vocab_size = 8192
        changed = self.tiny.to_dict()
        changed["vocab_size"] = 8192
        self.assertEqual(self.tiny.vocab_size, 768)
        self.assertNotEqual(ModelConfig.from_dict(changed), self.tiny)

    def test_strict_field_schema(self):
        valid = self.tiny.to_dict()
        for field in valid:
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, "missing="):
                ModelConfig.from_dict({key: value for key, value in valid.items() if key != field})
        with self.assertRaisesRegex(ValueError, "unknown="):
            ModelConfig.from_dict({**valid, "dropout": 0.1})
        with self.assertRaises(ValueError):
            ModelConfig.from_dict([1, 2, 3])

    def test_strict_json_syntax_duplicate_field_and_constants(self):
        config_json = json.dumps(self.tiny.to_dict())
        invalid = (
            config_json[:-1] + ',"vocab_size": 768}',
            config_json[:-1] + ',"vocab_size": 8192}',
            config_json[:-1] + ',"extra": NaN}',
            config_json[:-1] + ',"extra": Infinity}',
            "[]",
            "{",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            for value in invalid:
                path.write_text(value, encoding="utf-8")
                with self.subTest(value=value), self.assertRaises(ValueError):
                    ModelConfig.from_json(path)

    def test_positive_integer_fields_and_vocab_floor(self):
        for field in (
            "vocab_size", "context_length", "d_model", "n_layers", "n_q_heads",
            "n_kv_heads", "head_dim", "ffn_hidden_dim",
        ):
            for value in (True, False, 0, -1, 1.0, "2", None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    replace(self.tiny, **{field: value})
        with self.assertRaisesRegex(ValueError, "base vocabulary"):
            replace(self.tiny, vocab_size=258)
        self.assertEqual(replace(self.tiny, vocab_size=259).vocab_size, 259)

    def test_head_geometry(self):
        with self.assertRaisesRegex(ValueError, r"n_q_heads \* head_dim"):
            replace(self.tiny, d_model=65)
        with self.assertRaisesRegex(ValueError, "divisible"):
            replace(self.tiny, n_kv_heads=3)
        with self.assertRaisesRegex(ValueError, "divisible"):
            replace(self.tiny, n_kv_heads=8)
        with self.assertRaisesRegex(ValueError, "even"):
            replace(self.tiny, d_model=60, head_dim=15)

    def test_architecture_values_and_booleans(self):
        for field, values in {
            "norm": ["rmsnorm", None],
            "position": ["learned", True],
            "attention": ["mha", None],
            "activation": ["gelu", None],
            "tie_embeddings": [0, 1, "false", None],
            "linear_bias": [True, 0, "false", None],
            "profile": [" ", " tiny", "tiny ", "\n", "", True, "\ud800"],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    replace(self.tiny, **{field: value})
        self.assertFalse(replace(self.tiny, tie_embeddings=False).tie_embeddings)

    def test_binding_modes_and_hash_format(self):
        for mode in ("planned", "Frozen", "", True, None):
            with self.assertRaises(ValueError):
                replace(self.tiny, binding_mode=mode)
        for bad_hash in ("", "a"*63, "g"*64, "A"*64, 0, True, None):
            with self.subTest(bad_hash=bad_hash), self.assertRaises(ValueError):
                replace(self.tiny, tokenizer_sha256=bad_hash)
        with self.assertRaisesRegex(ValueError, "design_only"):
            replace(self.planned, tokenizer_sha256=CH02_SHA256)
        with self.assertRaisesRegex(ValueError, "frozen"):
            replace(self.planned, binding_mode="frozen")
        with self.assertRaisesRegex(ValueError, "requires tokenizer_path"):
            load_model_config(PROFILES / "tiny_frozen.json")
        with self.assertRaisesRegex(ValueError, "design_only"):
            load_model_config(PROFILES / "reference_planned.json", tokenizer_path=TOKENIZER)
        with self.assertRaisesRegex(ValueError, "design_only"):
            self.planned.validate_tokenizer(TOKENIZER)

    def test_wrong_hash_even_if_parsed_tokenizer_same(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tokenizer.json"
            path.write_bytes(TOKENIZER.read_bytes() + b"\n")
            self.assertEqual(ByteBPETokenizer.load(path).vocab_size, self.tiny.vocab_size)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.tiny.validate_tokenizer(path)

    def test_wrong_vocabulary_even_if_digest_matches(self):
        wrong_v = replace(self.tiny, vocab_size=8192)
        with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
            wrong_v.validate_tokenizer(TOKENIZER)

    def test_invalid_tokenizer_not_made_valid_by_matching_hash(self):
        corrupt = b'{"vocab_size":768}\n'
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad_tokenizer.json"
            path.write_bytes(corrupt)
            matching = replace(self.tiny, tokenizer_sha256=hashlib.sha256(corrupt).hexdigest())
            with self.assertRaises(ValueError):
                matching.validate_tokenizer(path)

    def test_binding_generalizes_without_claiming_ch02_identity(self):
        # another sound teaching snapshot linked to its own configuration, not as the CH02 tokenizer.
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "other_tokenizer.json"
            other = ByteBPETokenizer().fit(["ab", "ab"], vocab_size=260)
            other.save(path)
            custom = replace(
                self.tiny, profile="other_frozen", vocab_size=260,
                tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            self.assertEqual(custom.validate_tokenizer(path).vocab_size, 260)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.tiny.validate_tokenizer(path)


if __name__ == "__main__":
    unittest.main()
