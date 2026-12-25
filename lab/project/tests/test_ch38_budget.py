import unittest
from dataclasses import replace
from arabic_llm.ch38_budget import estimate_training_budget
from arabic_llm.model_config import ModelConfig

def sample():
    return ModelConfig(profile='budget_fixture', vocab_size=1024, context_length=256,
                       d_model=128, n_layers=4, n_q_heads=4, n_kv_heads=2, head_dim=32,
                       ffn_hidden_dim=384, binding_mode='design_only')

class CH38BudgetTests(unittest.TestCase):
    def test_practical_param_formula(self):
        b = estimate_training_budget(sample(), batch_size=2, sequence_length=128)
        self.assertEqual(b.unique_parameters, 918656)
        self.assertEqual(b.per_layer_parameters, 196864)

    def test_reference_param_formula(self):
        cfg = replace(sample(), vocab_size=8192, context_length=1024, d_model=384,
                      n_layers=8, n_q_heads=6, n_kv_heads=2, head_dim=64,
                      ffn_hidden_dim=1024)
        b = estimate_training_budget(cfg, batch_size=2, sequence_length=128)
        self.assertEqual(b.unique_parameters, 15735168)
        self.assertEqual(b.max_stored_kv_bytes_fp32, 8388608)

    def test_bytes(self):
        b = estimate_training_budget(sample(), batch_size=2, sequence_length=128)
        self.assertEqual(b.minimum_parameter_state_bytes_fp32, 14698496)
        self.assertEqual(b.kv_bytes_per_position_fp32, 2048)
        self.assertEqual(b.max_stored_kv_bytes_fp32, 524288)
        self.assertEqual(b.logits_bytes_fp32, 1048576)
        self.assertEqual(b.one_attention_score_tensor_bytes_fp32, 524288)

    def test_untied(self):
        b = estimate_training_budget(replace(sample(), tie_embeddings=False),
                                     batch_size=1, sequence_length=1)
        self.assertEqual(b.unique_parameters, 918656+1024*128)

    def test_invalid(self):
        for batch, length in [(0,1),(True,1),(1,False),(1,0),(1,257)]:
            with self.subTest(batch=batch, length=length), self.assertRaises(ValueError):
                estimate_training_budget(sample(), batch_size=batch, sequence_length=length)

    def test_quadratic_attention_vs_linear_logits(self):
        a = estimate_training_budget(sample(), batch_size=1, sequence_length=64)
        b = estimate_training_budget(sample(), batch_size=1, sequence_length=128)
        self.assertEqual(b.logits_bytes_fp32, 2*a.logits_bytes_fp32)
        self.assertEqual(b.one_attention_score_tensor_bytes_fp32, 4*a.one_attention_score_tensor_bytes_fp32)
