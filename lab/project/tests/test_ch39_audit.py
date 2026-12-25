import importlib.util
import math
from pathlib import Path
import unittest

p=Path(__file__).resolve().parents[1]/"scripts/audit_ch39.py"
s=importlib.util.spec_from_file_location("audit_ch39", p)
audit=importlib.util.module_from_spec(s); s.loader.exec_module(audit)

class CH39AuditTests(unittest.TestCase):
    def test_reference_equality(self):
        self.assertAlmostEqual(audit.dpo_loss(-8,-10,-8,-10,.2),math.log(2))

    def test_dpo_preference_relative(self):
        self.assertAlmostEqual(audit.dpo_loss(-7,-11,-8,-10,.2),.5130152523999526)
        self.assertLess(audit.dpo_loss(-7,-11,-8,-10,.2),math.log(2))

    def test_dpo_stability(self):
        self.assertTrue(math.isfinite(audit.dpo_loss(-10000,0,0,-10000,.2)))
        self.assertAlmostEqual(audit.dpo_loss(-10000,0,0,-10000,.2),4000.)

    def test_invalid_beta(self):
        for b in (0.,-1.,float("nan")):
            with self.assertRaises(ValueError):
                audit.dpo_loss(0,0,0,0,b)

    def test_geometry(self):
        c={"d_model":128,"vocab_size":1024,"n_layers":4,"ffn_hidden_dim":384,
           "n_kv_heads":2,"head_dim":32,"n_q_heads":4,"tie_embeddings":True,"linear_bias":False}
        shapes=audit.expected_shapes(c)
        self.assertEqual(len(shapes),38)
        self.assertEqual(sum(math.prod(s) for s in shapes.values()),918656)
        self.assertEqual(shapes["blocks.0.attention.qkv.k_weight"],[64,128])

    def test_typed_call_exact(self):
        r='{"v":1,"type":"call","tool":"add","args":{"a":1,"b":2}}'
        self.assertTrue(audit.strict_tool_match(r,'{"args":{"b":2,"a":1},"tool":"add","v":1,"type":"call"}'))
        self.assertFalse(audit.strict_tool_match(r,r.replace('"a":1','"a":true')))
        self.assertFalse(audit.strict_tool_match(r,r.replace('"a":1','"a":1.0')))
        self.assertFalse(audit.strict_tool_match(r,r.replace('"a":1','"a":4,"a":1')))

    def test_independent_data_split(self):
        d=audit.audit_data(audit.ROOT)
        self.assertEqual(d["unique_user_prompts"],96)
        self.assertEqual(d["eval_count"],24)
        self.assertEqual(d["group_counts"],{"train":30,"val":6,"test":12})

    def test_independent_byte_vocab(self):
        v=audit.build_byte_vocab(audit.load(audit.ROOT/"artifacts/ch38/tokenizer.json"))
        self.assertEqual(len(v),1021)
        self.assertEqual(audit.decode_reference([65,66],v),b"AB")
        with self.assertRaises(ValueError): audit.decode_reference([256],v)
