"""CH16 contract, parameter identity and end-to-end gradient checks."""
from dataclasses import replace
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from arabic_llm.model_config import ModelConfig
from arabic_llm.model_budget import parameter_counts
from arabic_llm.modern_decoder import ModernDecoderBlock, ModernDecoderLM
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def profile(name):
    return ModelConfig.from_json(ROOT / "configs" / "model" / (name + ".json"))


def small(**kwargs):
    cfg = ModelConfig(
        profile="test", vocab_size=259, context_length=8,
        d_model=8, n_layers=2, n_q_heads=4, n_kv_heads=2,
        head_dim=2, ffn_hidden_dim=12, binding_mode="design_only",
    )
    return replace(cfg, **kwargs)


def count(m):
    return sum(p.numel() for p in m.parameters())


class TestModernDecoder(unittest.TestCase):
    def test_tiny_frozen_count(self):
        m = ModernDecoderLM(profile("tiny_frozen"))
        self.assertEqual(count(m), 147776)
        self.assertEqual(m.expected_parameter_count, 147776)

    def test_tiny_planned_count(self):
        cfg = replace(profile("tiny_frozen"), profile="tiny_planned",
                      vocab_size=512, binding_mode="design_only", tokenizer_sha256=None)
        m = ModernDecoderLM(cfg)
        self.assertEqual(count(m), 131392)

    def test_reference_frozen_count(self):
        m = ModernDecoderLM(profile("reference_frozen"))
        self.assertEqual(count(m), 12884352)
        with torch.no_grad():
            y = m(torch.tensor([[1,2,ByteBPETokenizer.PAD_ID]]))
        self.assertEqual(y.shape, (1,3,768))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue((y[:,2] == 0).all())

    def test_reference_planned_count(self):
        m = ModernDecoderLM(profile("reference_planned"))
        self.assertEqual(count(m), 15735168)
        with torch.no_grad():
            y = m(torch.tensor([[0,8191]]))
        self.assertEqual(y.shape, (1,2,8192))
        self.assertTrue(torch.isfinite(y).all())

    def test_parameter_formula_varied_shapes(self):
        for kv in (1,2,4):
            for tied in (True,False):
                cfg = small(n_kv_heads=kv, tie_embeddings=tied)
                m = ModernDecoderLM(cfg)
                self.assertEqual(count(m), parameter_counts(cfg)["total"])
                self.assertEqual(count(m), m.expected_parameter_count)

    def test_no_bias_or_absolute_position(self):
        m = ModernDecoderLM(small())
        self.assertTrue(all("bias" not in k for k,_ in m.named_parameters()))
        self.assertTrue(all("position_weight" not in k for k,_ in m.named_parameters()))
        self.assertTrue(all(not block.ffn.has_bias for block in m.blocks))
        self.assertEqual(len(list(m.buffers())), 0)

    def test_tied_parameter_is_identical_object(self):
        m = ModernDecoderLM(small())
        self.assertIs(m.lm_head_weight, m.token_embedding.weight)
        self.assertEqual(m.lm_head_weight.data_ptr(), m.token_embedding.weight.data_ptr())

    def test_tied_keys_unique(self):
        m = ModernDecoderLM(small())
        keys = set(m.state_dict())
        self.assertIn("token_embedding.weight", keys)
        self.assertNotIn("lm_head_weight", keys)
        self.assertNotIn("output_weight", keys)
        self.assertEqual(set(dict(m.named_parameters())), keys)

    def test_untied_count_difference(self):
        a,b = ModernDecoderLM(small()), ModernDecoderLM(small(tie_embeddings=False))
        self.assertEqual(count(b)-count(a), a.config.vocab_size*a.config.d_model)
        self.assertIsNot(b.lm_head_weight,b.token_embedding.weight)
        self.assertNotEqual(b.lm_head_weight.data_ptr(),b.token_embedding.weight.data_ptr())
        self.assertIn("output_weight", b.state_dict())

    def test_identical_seed_common_weights(self):
        a = ModernDecoderLM(small(), seed=71, dtype=torch.float64)
        b = ModernDecoderLM(small(tie_embeddings=False), seed=71, dtype=torch.float64)
        for n,p in a.named_parameters():
            self.assertTrue(torch.equal(p, dict(b.named_parameters())[n]), n)

    def test_initialization_determinism(self):
        a,b = ModernDecoderLM(small(),seed=7),ModernDecoderLM(small(),seed=7)
        self.assertTrue(all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters())))
        c = ModernDecoderLM(small(),seed=8)
        self.assertFalse(torch.equal(a.token_embedding.weight,c.token_embedding.weight))

    def test_initialization_preserves_rng(self):
        rng = torch.random.get_rng_state().clone()
        ModernDecoderLM(small())
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_weights_independent_blocks(self):
        m=ModernDecoderLM(small())
        a,b=m.blocks
        self.assertIsNot(a.ffn.up_weight,b.ffn.up_weight)
        self.assertNotEqual(a.ffn.up_weight.data_ptr(),b.ffn.up_weight.data_ptr())
        self.assertFalse(torch.equal(a.ffn.up_weight,b.ffn.up_weight))

    def test_norm_initialization(self):
        m = ModernDecoderLM(small())
        for block in m.blocks:
            self.assertTrue((block.norm1.weight == 1).all())
            self.assertTrue((block.norm2.weight == 1).all())
        self.assertTrue((m.final_norm.weight == 1).all())

    def test_no_duplicate_optimizer_parameters(self):
        m=ModernDecoderLM(small())
        opt=torch.optim.AdamW(m.parameters(),lr=0.001)
        ids=[id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(ids.count(id(m.token_embedding.weight)),1)

    def test_tied_identity_after_dtype_conversion(self):
        m=ModernDecoderLM(small()).double()
        self.assertIs(m.lm_head_weight,m.token_embedding.weight)
        self.assertEqual(m(torch.tensor([[8,9]])).dtype,torch.float64)

    def test_forward_backward_shape(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        ids=torch.tensor([[1,2,256,3],[4,6,7,8]])
        y=m(ids)
        self.assertEqual(y.shape,(2,4,259))
        self.assertTrue(torch.isfinite(y).all())
        y.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_manual_head_projection(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        ids=torch.tensor([[1,2,256,3]])
        mask=ids.ne(m.pad_id)
        x=m.token_embedding(ids)
        for block in m.blocks:
            x=block(x,valid_mask=mask)
        x=m.final_norm(x).masked_fill(~mask.unsqueeze(-1),0.0)
        reference=F.linear(x,m.lm_head_weight)
        torch.testing.assert_close(m(ids),reference)

    def test_tied_gradient_sum_reference(self):
        a=ModernDecoderLM(small(),dtype=torch.float64,seed=77)
        b=ModernDecoderLM(small(tie_embeddings=False),dtype=torch.float64,seed=77)
        with torch.no_grad():
            b.output_weight.copy_(b.token_embedding.weight)
        ids=torch.tensor([[1,2,256,8],[9,7,1,2]])
        y1,y2=a(ids),b(ids)
        self.assertTrue(torch.equal(y1,y2))
        g=torch.linspace(-0.2,0.3,y1.numel(),dtype=y1.dtype).reshape_as(y1)
        (y1*g).sum().backward()
        (y2*g).sum().backward()
        torch.testing.assert_close(a.token_embedding.weight.grad,
                                   b.token_embedding.weight.grad+b.output_weight.grad,
                                   rtol=1e-10,atol=1e-10)
        for n,p in a.named_parameters():
            if n != "token_embedding.weight":
                torch.testing.assert_close(p.grad,dict(b.named_parameters())[n].grad,rtol=1e-10,atol=1e-10)

    def test_pad_input_has_no_lookup_gradient(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        pad=m.pad_id
        with torch.no_grad():
            m.token_embedding.weight[pad].fill_(3.0)
        x=m.token_embedding(torch.tensor([[pad,1,pad]]))
        self.assertTrue((x[:,[0,2]] == 0).all())
        x.sum().backward()
        self.assertTrue((m.token_embedding.weight.grad[pad] == 0).all())

    def test_pad_output_row_can_learn(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        pad=m.pad_id
        ids=torch.tensor([[1,pad,2]])
        self.assertTrue((m.token_embedding.weight[pad] == 0).all())
        y=m(ids)
        # PAD remains a softmax class even when target IDs are not PAD.
        loss=F.cross_entropy(y[0,0,:].unsqueeze(0),torch.tensor([2]))
        loss.backward()
        self.assertGreater(float(m.token_embedding.weight.grad[pad].abs().sum()),0.0)
        opt=torch.optim.SGD(m.parameters(),lr=0.01)
        opt.step()
        self.assertGreater(float(m.token_embedding.weight[pad].abs().sum()),0.0)
        self.assertTrue((m.token_embedding(ids)[0,1] == 0).all())
        self.assertTrue((m(ids)[0,1] == 0).all())

    def test_untied_pad_embedding_stays_zero_gradient(self):
        m=ModernDecoderLM(small(tie_embeddings=False),dtype=torch.float64)
        y=m(torch.tensor([[1,m.pad_id,2]]))
        F.cross_entropy(y[0,0].unsqueeze(0),torch.tensor([2])).backward()
        self.assertTrue((m.token_embedding.weight.grad[m.pad_id] == 0).all())
        self.assertGreater(float(m.output_weight.grad[m.pad_id].abs().sum()),0.)

    def test_all_pad_zero_logits_and_gradients(self):
        m=ModernDecoderLM(small())
        y=m(torch.full((2,3),m.pad_id,dtype=torch.long))
        self.assertTrue((y==0).all())
        y.sum().backward()
        self.assertTrue(all(p.grad is not None and (p.grad==0).all() for p in m.parameters()))

    def test_interior_pad_zero_logits(self):
        m=ModernDecoderLM(small())
        y=m(torch.tensor([[1,256,2,256]]))
        self.assertTrue((y[:,[1,3]]==0).all())

    def test_suffix_invariance(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        a=m(torch.tensor([[1,2,3,4,5]]))
        b=m(torch.tensor([[1,2,3,6,7]]))
        torch.testing.assert_close(a[:,:3],b[:,:3],atol=1e-11,rtol=1e-10)

    def test_prefix_length_invariance(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        a=m(torch.tensor([[1,2,3]]))
        b=m(torch.tensor([[1,2,3,4,5]]))
        torch.testing.assert_close(a,b[:,:3],atol=1e-11,rtol=1e-10)

    def test_batch_independence(self):
        m=ModernDecoderLM(small(),dtype=torch.float64)
        x=torch.tensor([[1,256,3],[4,5,6]])
        torch.testing.assert_close(m(x)[0],m(x[:1])[0],atol=1e-11,rtol=1e-10)

    def test_explicit_mask_matches(self):
        m=ModernDecoderLM(small())
        x=torch.tensor([[1,256,2]])
        self.assertTrue(torch.equal(m(x),m(x,valid_mask=x.ne(m.pad_id))))

    def test_context_limit_inclusive(self):
        m=ModernDecoderLM(small())
        self.assertEqual(m(torch.arange(8).reshape(1,8)).shape,(1,8,259))

    def test_noncontiguous_input(self):
        m=ModernDecoderLM(small())
        ids=torch.arange(8).reshape(4,2).T
        self.assertFalse(ids.is_contiguous())
        torch.testing.assert_close(m(ids),m(ids.contiguous()))

    def test_low_dtype_contract(self):
        ids=torch.tensor([[1,2,256]])
        for dtype in (torch.float32,torch.float64,torch.float16,torch.bfloat16):
            m=ModernDecoderLM(small(),dtype=dtype)
            y=m(ids)
            self.assertEqual(y.dtype,dtype)
            self.assertTrue(torch.isfinite(y).all())
            y.float().square().sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_external_autocast_is_disabled(self):
        m=ModernDecoderLM(small())
        ids=torch.tensor([[1,2,3]])
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
            y=m(ids)
        self.assertEqual(y.dtype,torch.float32)
        self.assertTrue(torch.equal(y,m(ids)))

    def test_reject_mask_mismatch(self):
        m=ModernDecoderLM(small())
        with self.assertRaisesRegex(ValueError,"valid_mask"):
            m(torch.tensor([[1,256]]),valid_mask=torch.tensor([[True,True]]))

    def test_reject_mask_wrong_shape(self):
        m=ModernDecoderLM(small())
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,2]]),valid_mask=torch.tensor([True,True]))

    def test_reject_mask_wrong_dtype(self):
        m=ModernDecoderLM(small())
        with self.assertRaises(TypeError):
            m(torch.tensor([[1,2]]),valid_mask=torch.tensor([[1,1]]))

    def test_reject_ids_dtype(self):
        m=ModernDecoderLM(small())
        for dtype in (torch.float32,torch.int32,torch.bool):
            with self.assertRaises(TypeError):
                m(torch.zeros((1,2),dtype=dtype))

    def test_reject_ids_non_tensor(self):
        with self.assertRaises(TypeError):
            ModernDecoderLM(small())([[1,2]])

    def test_reject_ids_shape(self):
        m=ModernDecoderLM(small())
        for shape in [(2,),(1,2,1),(0,2),(1,0)]:
            with self.assertRaises(ValueError):
                m(torch.zeros(shape,dtype=torch.long))

    def test_reject_ids_range(self):
        m=ModernDecoderLM(small())
        for value in (-1,m.config.vocab_size):
            with self.assertRaisesRegex(ValueError,"range"):
                m(torch.tensor([[1,value]]))

    def test_reject_context_overflow(self):
        with self.assertRaisesRegex(ValueError,"context_length"):
            ModernDecoderLM(small())(torch.zeros((1,9),dtype=torch.long))

    def test_reject_meta(self):
        m=ModernDecoderLM(small())
        with self.assertRaises(ValueError):
            m(torch.empty((1,2),dtype=torch.long,device="meta"))
        with self.assertRaises(ValueError):
            ModernDecoderLM(small(),device="meta")

    def test_reject_invalid_init(self):
        c=small()
        with self.assertRaises(TypeError):
            ModernDecoderLM(None)
        with self.assertRaises(ValueError):
            ModernDecoderLM(c,seed=2**63)
        with self.assertRaises(ValueError):
            ModernDecoderLM(c,dtype=torch.int64)
        with self.assertRaises(ValueError):
            ModernDecoderLM(c,base=1)
        with self.assertRaises(ValueError):
            ModernDecoderLM(c,eps=0)

    def test_reject_nonfinite_embedding(self):
        m=ModernDecoderLM(small())
        with torch.no_grad():
            m.token_embedding.weight[0,0]=float("nan")
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,2]]))

    def test_reject_nonfinite_output(self):
        m=ModernDecoderLM(small(tie_embeddings=False))
        with torch.no_grad():
            m.output_weight[0,0]=float("inf")
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,2]]))

    def test_reject_nonfinite_ffn_weight(self):
        m=ModernDecoderLM(small())
        with torch.no_grad():
            m.blocks[0].ffn.gate_weight[0,0]=float("inf")
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,2]]))

    def test_state_dict_roundtrip_and_tying(self):
        a,b=ModernDecoderLM(small(),seed=11),ModernDecoderLM(small(),seed=12)
        result=b.load_state_dict(a.state_dict(),strict=True)
        self.assertEqual(result.missing_keys,[])
        self.assertEqual(result.unexpected_keys,[])
        self.assertIs(b.lm_head_weight,b.token_embedding.weight)
        ids=torch.tensor([[1,2]])
        self.assertTrue(torch.equal(a(ids),b(ids)))

    def test_strict_load_tied_untied_incompatible(self):
        a=ModernDecoderLM(small())
        b=ModernDecoderLM(small(tie_embeddings=False))
        with self.assertRaises(RuntimeError):
            a.load_state_dict(b.state_dict(),strict=True)
        with self.assertRaises(RuntimeError):
            b.load_state_dict(a.state_dict(),strict=True)

    def test_optimizer_step(self):
        m=ModernDecoderLM(small())
        ids=torch.tensor([[1,2,3,4]])
        opt=torch.optim.AdamW(m.parameters(),lr=0.001)
        old=m.token_embedding.weight.detach().clone()
        y=m(ids)[:,:-1]
        F.cross_entropy(y.reshape(-1,259),ids[:,1:].reshape(-1)).backward()
        opt.step()
        self.assertFalse(torch.equal(m.token_embedding.weight,old))
        self.assertIs(m.lm_head_weight,m.token_embedding.weight)
        self.assertTrue(torch.isfinite(m(ids)).all())

    def test_block_contract(self):
        block=ModernDecoderBlock(small(),dtype=torch.float64)
        x=torch.ones((2,4,8),dtype=torch.float64,requires_grad=True)
        mask=torch.tensor([[True,False,True,False],[False,False,False,False]])
        y=block(x,valid_mask=mask)
        self.assertEqual(y.shape,x.shape)
        self.assertTrue((y[~mask]==0).all())
        y.square().sum().backward()
        self.assertTrue((x.grad[~mask]==0).all())

    def test_block_rejects_wrong_dims_and_nonfinite(self):
        block=ModernDecoderBlock(small())
        for x in (torch.zeros((1,2,7)),torch.zeros((1,9,8)),
                  torch.full((1,2,8),float("inf"))):
            with self.assertRaises(ValueError):
                block(x)

    def test_block_parameter_formula(self):
        cfg=small()
        block=ModernDecoderBlock(cfg)
        self.assertEqual(count(block),parameter_counts(cfg)["block_per_layer"])


if __name__ == "__main__":
    unittest.main()
