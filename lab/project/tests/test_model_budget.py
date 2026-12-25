"""Tests of the theoretical counts in CH04; independent of PyTorch."""

from dataclasses import replace
from pathlib import Path
import unittest

from arabic_llm.model_budget import (
    forward_matmul_flops,
    fp32_static_bytes,
    parameter_counts,
    tensor_memory_budget,
    token_budget_heuristic,
)
from arabic_llm.model_config import load_model_config

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "artifacts" / "tokenizer_ch02.json"
CONFIG_DIR = ROOT / "configs" / "model"


class ModelBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tiny = load_model_config(
            CONFIG_DIR / "tiny_frozen.json", tokenizer_path=TOKENIZER
        )
        cls.frozen = load_model_config(
            CONFIG_DIR / "reference_frozen.json", tokenizer_path=TOKENIZER
        )
        cls.planned = load_model_config(CONFIG_DIR / "reference_planned.json")

    def test_exact_tiny_inventory(self):
        p = parameter_counts(self.tiny)
        self.assertEqual(
            p,
            {
                "embedding": 49152,
                "lm_head": 0,
                "q_per_layer": 4096,
                "k_per_layer": 2048,
                "v_per_layer": 2048,
                "o_per_layer": 4096,
                "attention_per_layer": 12288,
                "gate_per_layer": 12288,
                "up_per_layer": 12288,
                "down_per_layer": 12288,
                "ffn_per_layer": 36864,
                "rmsnorm_1_per_layer": 64,
                "rmsnorm_2_per_layer": 64,
                "rmsnorm_per_layer": 128,
                "block_per_layer": 49280,
                "all_blocks": 98560,
                "final_rmsnorm": 64,
                "rope_trainable": 0,
                "total": 147776,
            },
        )

    def test_exact_reference_counts(self):
        for config, embedding, total in (
            (self.frozen, 294912, 12884352),
            (self.planned, 3145728, 15735168),
        ):
            with self.subTest(profile=config.profile):
                p = parameter_counts(config)
                self.assertEqual(p["embedding"], embedding)
                self.assertEqual(p["q_per_layer"], 147456)
                self.assertEqual(p["k_per_layer"], 49152)
                self.assertEqual(p["v_per_layer"], 49152)
                self.assertEqual(p["o_per_layer"], 147456)
                self.assertEqual(p["attention_per_layer"], 393216)
                self.assertEqual(p["ffn_per_layer"], 1179648)
                self.assertEqual(p["rmsnorm_per_layer"], 768)
                self.assertEqual(p["block_per_layer"], 1573632)
                self.assertEqual(p["all_blocks"], 12589056)
                self.assertEqual(p["final_rmsnorm"], 384)
                self.assertEqual(p["total"], total)

    def test_vocab_binding_changes_only_embedding(self):
        frozen = parameter_counts(self.frozen)
        planned = parameter_counts(self.planned)
        delta = (8192 - 768) * 384
        self.assertEqual(planned["embedding"] - frozen["embedding"], delta)
        self.assertEqual(planned["total"] - frozen["total"], delta)
        self.assertEqual(planned["all_blocks"], frozen["all_blocks"])

    def test_untied_counts_and_equal_matmul_work(self):
        untied = replace(self.tiny, tie_embeddings=False)
        tied_p = parameter_counts(self.tiny)
        untied_p = parameter_counts(untied)
        self.assertEqual(untied_p["lm_head"], 768 * 64)
        self.assertEqual(untied_p["total"], 196928)
        self.assertEqual(
            untied_p["total"] - tied_p["total"], tied_p["embedding"]
        )
        # tying lowers the unique weight; it does not remove the vocabulary projection.
        self.assertEqual(
            forward_matmul_flops(untied, batch_size=2, sequence_length=32),
            forward_matmul_flops(self.tiny, batch_size=2, sequence_length=32),
        )

    def test_gqa_vs_mha_projection_count(self):
        mha = replace(self.tiny, n_kv_heads=self.tiny.n_q_heads)
        gqa_p = parameter_counts(self.tiny)
        mha_p = parameter_counts(mha)
        self.assertEqual(mha_p["k_per_layer"], 4096)
        self.assertEqual(mha_p["v_per_layer"], 4096)
        self.assertEqual(mha_p["total"] - gqa_p["total"], 8192)

    def test_static_fp32_exact(self):
        s = fp32_static_bytes(self.planned)
        self.assertEqual(s["weights"], 62940672)
        self.assertEqual(s["gradients"], 62940672)
        self.assertEqual(s["adam_first_moment"], 62940672)
        self.assertEqual(s["adam_second_moment"], 62940672)
        self.assertEqual(s["adam_moments"], 125881344)
        self.assertEqual(s["weights_gradients_moments"], 251762688)

    def test_tensor_shapes_bytes_and_cache_tiny(self):
        result = tensor_memory_budget(self.tiny, batch_size=2, sequence_length=128)
        t = result["tensors"]
        self.assertEqual(
            t["embedding_output"],
            {"shape": [2,128,64], "elements": 16384,
             "bytes_per_element": 2, "bytes": 32768},
        )
        self.assertEqual(t["query"]["shape"], [2,4,128,16])
        self.assertEqual(t["key"]["shape"], [2,2,128,16])
        self.assertEqual(t["value"]["shape"], [2,2,128,16])
        self.assertEqual(t["expanded_key_reference"]["bytes"], 32768)
        self.assertEqual(t["attention_scores_dense"]["shape"], [2,4,128,128])
        self.assertEqual(t["attention_scores_dense"]["bytes"], 262144)
        self.assertEqual(t["ffn_gate"]["shape"], [2,128,192])
        self.assertEqual(t["logits"]["shape"], [2,128,768])
        self.assertEqual(t["logits"]["bytes"], 393216)
        self.assertEqual(t["kv_cache_gqa"]["shape"], [2,2,2,2,128,16])
        self.assertEqual(t["kv_cache_gqa"]["bytes"], 65536)
        self.assertEqual(t["kv_cache_mha"]["bytes"], 131072)
        self.assertNotIn("peak_bytes", result)
        self.assertNotIn("total_bytes", result)

    def test_reference_cache_exact(self):
        t = tensor_memory_budget(
            self.planned, batch_size=1, sequence_length=1024,
        )["tensors"]
        self.assertEqual(t["kv_cache_gqa"]["bytes"], 4 * 1024**2)
        self.assertEqual(t["kv_cache_mha"]["bytes"], 12 * 1024**2)
        self.assertEqual(t["logits"]["bytes"], 16 * 1024**2)

    def test_scaling_with_sequence_and_dtype(self):
        a = tensor_memory_budget(
            self.tiny, batch_size=1, sequence_length=32,
        )["tensors"]
        b = tensor_memory_budget(
            self.tiny, batch_size=2, sequence_length=64,
        )["tensors"]
        self.assertEqual(b["logits"]["bytes"], 4 * a["logits"]["bytes"])
        self.assertEqual(b["kv_cache_gqa"]["bytes"], 4 * a["kv_cache_gqa"]["bytes"])
        self.assertEqual(
            b["attention_scores_dense"]["bytes"],
            8 * a["attention_scores_dense"]["bytes"],
        )
        c = tensor_memory_budget(
            self.tiny, batch_size=1, sequence_length=32,
            activation_bytes_per_element=4, cache_bytes_per_element=1,
        )["tensors"]
        self.assertEqual(c["logits"]["bytes"], 2 * a["logits"]["bytes"])
        self.assertEqual(c["kv_cache_gqa"]["bytes"], a["kv_cache_gqa"]["bytes"] // 2)

    def test_dense_forward_exact(self):
        f = forward_matmul_flops(self.tiny, batch_size=1, sequence_length=128)
        self.assertEqual(f["attention_mode"], "dense")
        self.assertEqual(f["attention_pairs_per_sequence"], 16384)
        self.assertEqual(f["qkv_projection_per_layer"], 2097152)
        self.assertEqual(f["attention_qk_per_layer"], 2097152)
        self.assertEqual(f["attention_av_per_layer"], 2097152)
        self.assertEqual(f["attention_out_projection_per_layer"], 1048576)
        self.assertEqual(f["ffn_per_layer"], 9437184)
        self.assertEqual(f["block_per_layer"], 16777216)
        self.assertEqual(f["all_blocks"], 33554432)
        self.assertEqual(f["lm_head_projection"], 12582912)
        self.assertEqual(f["total"], 46137344)

    def test_triangular_forward_ideal_pairs(self):
        f = forward_matmul_flops(
            self.tiny, batch_size=1, sequence_length=128,
            attention_mode="triangular",
        )
        self.assertEqual(f["attention_pairs_per_sequence"], 8256)
        self.assertEqual(f["attention_qk_per_layer"], 1056768)
        self.assertEqual(f["attention_av_per_layer"], 1056768)
        self.assertEqual(f["total"], 41975808)

    def test_flops_scaling_and_single_token(self):
        base = forward_matmul_flops(self.tiny, batch_size=1, sequence_length=32)
        scaled = forward_matmul_flops(self.tiny, batch_size=3, sequence_length=64)
        self.assertEqual(scaled["ffn_per_layer"], 6 * base["ffn_per_layer"])
        self.assertEqual(scaled["attention_qk_per_layer"], 12 * base["attention_qk_per_layer"])
        dense = forward_matmul_flops(self.tiny, batch_size=1, sequence_length=1)
        triangular = forward_matmul_flops(
            self.tiny, batch_size=1, sequence_length=1, attention_mode="triangular",
        )
        self.assertEqual(dense["total"], triangular["total"])

    def test_illustrative_token_budget(self):
        self.assertEqual(token_budget_heuristic(self.tiny), 2955520)
        self.assertEqual(token_budget_heuristic(self.planned), 314703360)
        self.assertEqual(token_budget_heuristic(self.tiny, tokens_per_parameter=5), 738880)

    def test_invalid_budget_inputs(self):
        for bad in (True, False, 0, -1, 1.5, "1"):
            for function in (tensor_memory_budget, forward_matmul_flops):
                with self.subTest(function=function.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        function(self.tiny, batch_size=bad, sequence_length=1)
                    with self.assertRaises(ValueError):
                        function(self.tiny, batch_size=1, sequence_length=bad)
            with self.assertRaises(ValueError):
                token_budget_heuristic(self.tiny, tokens_per_parameter=bad)
            with self.assertRaises(ValueError):
                tensor_memory_budget(
                    self.tiny, batch_size=1, sequence_length=1,
                    activation_bytes_per_element=bad,
                )
            with self.assertRaises(ValueError):
                tensor_memory_budget(
                    self.tiny, batch_size=1, sequence_length=1,
                    cache_bytes_per_element=bad,
                )
        for function in (tensor_memory_budget, forward_matmul_flops):
            with self.assertRaises(ValueError):
                function(self.tiny, batch_size=1, sequence_length=129)
        with self.assertRaises(ValueError):
            forward_matmul_flops(
                self.tiny, batch_size=1, sequence_length=1, attention_mode="sparse",
            )
        with self.assertRaises(TypeError):
            parameter_counts({"vocab_size": 768})


if __name__ == "__main__":
    unittest.main()
