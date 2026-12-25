"""CH14: an independent check of the grouping, causality, the gradients and the cumulative model."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch

from arabic_llm.causal_attention import causal_scaled_dot_product_attention
from arabic_llm.classical_decoder import ClassicalConfig
from arabic_llm.classical_training import train_classical_epoch, evaluate_classical
from arabic_llm.gqa_attention import (
    GQACausalAttention,
    grouped_causal_scaled_dot_product_attention as grouped,
)
from arabic_llm.gqa_decoder import GQADecoderLM
from arabic_llm.rmsnorm import RMSNorm
from arabic_llm.rope_attention import RoPECausalMultiHeadAttention
from arabic_llm.rope_decoder import RoPEDecoderLM
from arabic_llm.tensor_batch import collate_content_ids


def random_tensor(shape, dtype=torch.float64, seed=2026):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def inputs(hq=4, hkv=2, *, dtype=torch.float64, dv=6):
    return (
        random_tensor((2, hq, 5, 4), dtype, 100),
        random_tensor((2, hkv, 5, 4), dtype, 101),
        random_tensor((2, hkv, 5, dv), dtype, 102),
    )


def repeat_reference(q, k, v, mask=None):
    """A reference that uses explicit repetition and PyTorch's independent softmax."""
    g = q.size(1) // k.size(1)
    dtype = q.dtype
    wt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    qr, kr, vr = q.to(wt), k.to(wt).repeat_interleave(g, dim=1), v.to(wt).repeat_interleave(g, dim=1)
    score = qr @ kr.transpose(-2, -1) / math.sqrt(q.size(-1))
    t = q.size(2)
    allowed = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()[None, None]
    if mask is not None:
        allowed = allowed & mask[:, None, :, None] & mask[:, None, None, :]
    masked = score.masked_fill(~allowed, float("-inf"))
    safe = torch.where(allowed.any(-1, keepdim=True), masked, torch.zeros_like(masked))
    a = torch.softmax(safe, dim=-1).masked_fill(~allowed, 0.)
    return (a @ vr).to(dtype), a.to(dtype)


class TestGroupedPrimitive(unittest.TestCase):
    def test_shape_and_value_width(self):
        q,k,v = inputs()
        out,w = grouped(q,k,v)
        self.assertEqual(out.shape, (2,4,5,6))
        self.assertEqual(w.shape, (2,4,5,5))

    def test_scalar_reference_mapping(self):
        q,k,v = inputs()
        mask = torch.tensor([[True, False, True, True, False], [False, False, True, True, True]])
        got_c, got_w = grouped(q,k,v,valid_mask=mask)
        expected_c = torch.zeros_like(got_c)
        expected_w = torch.zeros_like(got_w)
        for b in range(q.size(0)):
            for h in range(q.size(1)):
                kh = h // 2
                for i in range(q.size(2)):
                    if not bool(mask[b,i]):
                        continue
                    js = [j for j in range(i+1) if bool(mask[b,j])]
                    logits = [math.fsum(float(q[b,h,i,d])*float(k[b,kh,j,d])
                                        for d in range(4))/2. for j in js]
                    exp = [math.exp(z-max(logits)) for z in logits]
                    probs = [z/math.fsum(exp) for z in exp]
                    for j,p in zip(js,probs):
                        expected_w[b,h,i,j] = p
                    for d in range(v.size(-1)):
                        expected_c[b,h,i,d] = math.fsum(p*float(v[b,kh,j,d]) for j,p in zip(js,probs))
        torch.testing.assert_close(got_c, expected_c, atol=2e-13, rtol=2e-13)
        torch.testing.assert_close(got_w, expected_w, atol=2e-13, rtol=2e-13)

    def test_distinct_kv_heads_mapping(self):
        q = torch.zeros(1,4,1,4, dtype=torch.float64)
        k = torch.zeros(1,2,1,4, dtype=torch.float64)
        v = torch.tensor([[[[3.]],[[7.]]]],dtype=torch.float64)
        c,w = grouped(q,k,v)
        self.assertEqual(c.flatten().tolist(), [3.,3.,7.,7.])
        torch.testing.assert_close(w, torch.ones_like(w))

    def test_mha_exact_prior_primitive(self):
        q,k,v = inputs(hkv=4)
        mask = torch.tensor([[True,False,True,True,False],[False]*5])
        a,b = grouped(q,k,v,valid_mask=mask)
        c,d = causal_scaled_dot_product_attention(q,k,v,valid_mask=mask)
        self.assertTrue(torch.equal(a,c))
        self.assertTrue(torch.equal(b,d))

    def test_mqa_reference(self):
        q,k,v = inputs(hkv=1)
        a,b = grouped(q,k,v)
        c,d = repeat_reference(q,k,v)
        torch.testing.assert_close(a,c,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(b,d,atol=1e-13,rtol=1e-13)

    def test_gqa_non_power_of_two_group(self):
        q,k,v = inputs(hq=6,hkv=2)
        for a,b in zip(grouped(q,k,v),repeat_reference(q,k,v)):
            torch.testing.assert_close(a,b,atol=1e-13,rtol=1e-13)

    def test_no_kv_repeat_calls(self):
        q,k,v = inputs()
        # this protection does not claim to measure the library's internal peak memory.
        with patch.object(torch.Tensor, "repeat_interleave", side_effect=AssertionError("repeat KV")), \
             patch.object(torch.Tensor, "repeat", side_effect=AssertionError("repeat KV")), \
             patch("torch.repeat_interleave", side_effect=AssertionError("repeat KV")):
            c,w = grouped(q,k,v)
        self.assertEqual(c.shape[:3], q.shape[:3])

    def test_fp32_outputs(self):
        q,k,v = inputs(dtype=torch.float32)
        a,b = grouped(q,k,v)
        c,d = repeat_reference(q,k,v)
        self.assertEqual(a.dtype, torch.float32)
        torch.testing.assert_close(a,c,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(b,d,atol=1e-6,rtol=1e-5)

    def test_fp16_outputs_and_backward(self):
        self._low_precision(torch.float16, 2e-3)

    def test_bf16_outputs_and_backward(self):
        self._low_precision(torch.bfloat16, 1e-2)

    def _low_precision(self, dtype, tol):
        q,k,v = [u.requires_grad_() for u in inputs(dtype=dtype)]
        a,b = grouped(q,k,v)
        c,d = repeat_reference(q,k,v)
        self.assertEqual(a.dtype,dtype)
        self.assertEqual(b.dtype,dtype)
        torch.testing.assert_close(a,c,atol=tol,rtol=tol)
        torch.testing.assert_close(b,d,atol=tol,rtol=tol)
        (a.float().square().sum()+b.float().square().sum()).backward()
        self.assertTrue(all(u.grad is not None and u.grad.isfinite().all() for u in (q,k,v)))

    def test_autocast_does_not_change_fp32(self):
        args = inputs(dtype=torch.float32)
        a,b = grouped(*args)
        with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
            c,d = grouped(*args)
        self.assertTrue(torch.equal(a,c))
        self.assertTrue(torch.equal(b,d))

    def test_noncontiguous_inputs(self):
        # transpose to make heads that are not contiguous in memory, as happens after the projection.
        q = random_tensor((2,5,4,4)).transpose(1,2)
        k = random_tensor((2,5,2,4)).transpose(1,2)
        v = random_tensor((2,5,2,6)).transpose(1,2)
        self.assertFalse(q.is_contiguous())
        for a,b in zip(grouped(q,k,v),repeat_reference(q,k,v)):
            torch.testing.assert_close(a,b,atol=1e-13,rtol=1e-13)

    def test_row_sums_and_upper_triangle(self):
        q,k,v = inputs()
        _,w = grouped(q,k,v)
        torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]))
        self.assertEqual(w.triu(diagonal=1).count_nonzero().item(),0)

    def test_all_pad_and_gradient(self):
        q,k,v = [u.requires_grad_() for u in inputs()]
        a,b = grouped(q,k,v,valid_mask=torch.zeros(2,5,dtype=torch.bool))
        self.assertEqual(a.count_nonzero().item(),0)
        self.assertEqual(b.count_nonzero().item(),0)
        (a.sum()+b.sum()).backward()
        self.assertTrue(all(u.grad is not None and u.grad.count_nonzero()==0 for u in (q,k,v)))

    def test_left_right_internal_padding(self):
        q,k,v = inputs()
        mask = torch.tensor([[False,True,False,True,False],[True,True,True,False,False]])
        a,b = grouped(q,k,v,valid_mask=mask)
        c,d = repeat_reference(q,k,v,mask)
        torch.testing.assert_close(a,c,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(b,d,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(b.sum(-1),mask[:,None].expand(2,4,5).to(b.dtype))
        self.assertEqual(a.masked_select(~mask[:,None,:,None]).count_nonzero().item(),0)
        self.assertEqual(b.masked_select(~mask[:,None,None,:]).count_nonzero().item(),0)

    def test_prefix_invariance(self):
        q,k,v = inputs()
        a,b = grouped(q,k,v)
        for u in (q,k,v):
            u[:,:,3:] += 50
        c,d = grouped(q,k,v)
        self.assertTrue(torch.equal(a[:,:,:3],c[:,:,:3]))
        self.assertTrue(torch.equal(b[:,:,:3],d[:,:,:3]))

    def test_one_token(self):
        q,k,v = inputs()
        a,b = grouped(q[:,:,:1],k[:,:,:1],v[:,:,:1])
        self.assertTrue(torch.equal(a,v[:,:,:1].repeat_interleave(2,dim=1)))
        self.assertTrue(torch.equal(b,torch.ones_like(b)))

    def test_gradients_match_repeat_reference(self):
        for hkv in (1,2,4):
            with self.subTest(hkv=hkv):
                q,k,v = [u.requires_grad_() for u in inputs(hkv=hkv)]
                q2,k2,v2 = [u.detach().clone().requires_grad_() for u in (q,k,v)]
                mask = torch.tensor([[True,True,False,True,False],[False]*5])
                c,a = grouped(q,k,v,valid_mask=mask)
                r,b = repeat_reference(q2,k2,v2,mask)
                wc = random_tensor(c.shape,seed=10)
                wa = random_tensor(a.shape,seed=11)
                (c*wc).sum().add((a*wa).sum()).backward()
                (r*wc).sum().add((b*wa).sum()).backward()
                for x,y in zip((q,k,v),(q2,k2,v2)):
                    torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)

    def test_shared_value_gradient_sums_per_group(self):
        q = torch.zeros(1,4,1,2,dtype=torch.float64,requires_grad=True)
        k = torch.zeros(1,2,1,2,dtype=torch.float64,requires_grad=True)
        v = torch.tensor([[[[3.]],[[7.]]]],dtype=torch.float64,requires_grad=True)
        c,_ = grouped(q,k,v)
        gradient = torch.tensor([[[[1.]],[[2.]],[[4.]],[[8.]]]],dtype=torch.float64)
        (c*gradient).sum().backward()
        self.assertEqual(v.grad.flatten().tolist(),[3.,12.])
        self.assertEqual(q.grad.count_nonzero(),0)
        self.assertEqual(k.grad.count_nonzero(),0)

    def test_gradcheck_small(self):
        args = tuple(random_tensor(s,seed=i).requires_grad_() for i,s in enumerate(
            ((1,4,2,2),(1,2,2,2),(1,2,2,1))))
        self.assertTrue(torch.autograd.gradcheck(grouped,args,eps=1e-6,atol=1e-5,rtol=1e-4))

    def test_bad_head_count(self):
        for hq,hkv in [(3,2),(2,3)]:
            with self.subTest(hq=hq,hkv=hkv),self.assertRaisesRegex(ValueError,"divisible"):
                grouped(*inputs(hq=hq,hkv=hkv))

    def test_bad_shape(self):
        q,k,v = inputs()
        for a,b,c in [(q[:1],k,v),(q,k[:,:,:4],v),(q,k[...,:3],v),(q,k,v[:,:1])]:
            with self.subTest(shapes=(a.shape,b.shape,c.shape)),self.assertRaises(ValueError):
                grouped(a,b,c)

    def test_bad_rank(self):
        q,k,v = inputs()
        with self.assertRaises(ValueError):
            grouped(q.squeeze(0)[0],k,v)

    def test_empty_inputs(self):
        q,k,v = inputs()
        with self.assertRaises(ValueError):
            grouped(q[:,:0],k,v)

    def test_bad_dtype(self):
        q,k,v = inputs()
        with self.assertRaises(TypeError):
            grouped(q.long(),k,v)
        with self.assertRaises(TypeError):
            grouped(q,k.float(),v)

    def test_bad_nonfinite(self):
        q,k,v = inputs()
        for pos in range(3):
            for bad in (float("nan"),float("inf"),float("-inf")):
                args = [x.clone() for x in (q,k,v)]
                args[pos].view(-1)[0] = bad
                with self.subTest(pos=pos,bad=bad),self.assertRaises(ValueError):
                    grouped(*args)

    def test_meta_rejected(self):
        q,k,v = inputs()
        with self.assertRaises(ValueError):
            grouped(q.to("meta"),k,v)

    def test_sparse_rejected(self):
        q,k,v = inputs()
        with self.assertRaises(ValueError):
            grouped(q.to_sparse(),k,v)

    def test_mask_dtype_shape(self):
        q,k,v = inputs()
        with self.assertRaises(TypeError):
            grouped(q,k,v,valid_mask=torch.ones(2,5))
        with self.assertRaises(ValueError):
            grouped(q,k,v,valid_mask=torch.ones(2,4,dtype=torch.bool))
        with self.assertRaises(ValueError):
            grouped(q,k,v,valid_mask=torch.ones(2,5,dtype=torch.bool,device="meta"))

    def test_dot_overflow_detected(self):
        q = torch.full((1,2,2,4),1e30)
        k = torch.full((1,1,2,4),1e30)
        v = torch.ones_like(k)
        with self.assertRaisesRegex(ValueError,"dot products"):
            grouped(q,k,v)


class TestGQAAttention(unittest.TestCase):
    def test_projection_compressed_dimensions(self):
        model = GQACausalAttention(16,4,2,dtype=torch.float64)
        q,k,v = model.qkv(random_tensor((2,5,16)))
        self.assertEqual(q.shape,(2,5,16))
        self.assertEqual(k.shape,(2,5,8))
        self.assertEqual(v.shape,(2,5,8))
        self.assertEqual(model.qkv.q_weight.shape,(16,16))
        self.assertEqual(model.qkv.k_weight.shape,(8,16))
        self.assertEqual(model.qkv.v_weight.shape,(8,16))

    def test_selected_heads_exact(self):
        for hkv in (1,2,4):
            with self.subTest(hkv=hkv):
                base = RoPECausalMultiHeadAttention(16,4,seed=5,dtype=torch.float64)
                gqa = GQACausalAttention(16,4,hkv,seed=5,dtype=torch.float64)
                self.assertTrue(torch.equal(gqa.qkv.q_weight,base.qkv.q_weight))
                self.assertTrue(torch.equal(gqa.out_weight,base.out_weight))
                for n in ("k_weight","v_weight"):
                    expected = getattr(base.qkv,n).reshape(4,4,16)[::4//hkv].reshape(hkv*4,16)
                    self.assertTrue(torch.equal(expected,getattr(gqa.qkv,n)),n)
                self.assertEqual(set(dict(gqa.named_parameters())),set(dict(base.named_parameters())))

    def test_parameter_count_per_layer(self):
        d=16
        for hkv in (1,2,4):
            m = GQACausalAttention(d,4,hkv)
            self.assertEqual(sum(p.numel() for p in m.parameters()),2*d*d+2*d*(d//4)*hkv)

    def test_reference_with_offset_and_mask(self):
        m = GQACausalAttention(16,4,2,dtype=torch.float64,base=370)
        x = random_tensor((2,5,16))
        mask = torch.tensor([[True,True,False,True,False],[False]*5])
        q = (x @ m.qkv.q_weight.T).reshape(2,5,4,4).transpose(1,2)
        k = (x @ m.qkv.k_weight.T).reshape(2,5,2,4).transpose(1,2)
        v = (x @ m.qkv.v_weight.T).reshape(2,5,2,4).transpose(1,2)
        c,w = repeat_reference(m.rope(q,offset=7),m.rope(k,offset=7),v,mask)
        expected = (c.transpose(1,2).reshape(2,5,16) @ m.out_weight.T).masked_fill(~mask[:,:,None],0)
        y,a = m(x,valid_mask=mask,offset=7)
        torch.testing.assert_close(y,expected,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(a,w,atol=1e-13,rtol=1e-13)

    def test_k_rotated_in_compressed_shape_and_v_untouched(self):
        m = GQACausalAttention(16,4,2,dtype=torch.float64)
        x = random_tensor((2,5,16))
        shapes=[]
        handle=m.rope.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
        try:
            y,w=m(x,offset=8)
        finally:
            handle.remove()
        self.assertEqual(shapes,[(2,4,5,4),(2,2,5,4)])
        q,k,v=m.qkv(x)
        q=m.rope(q.reshape(2,5,4,4).transpose(1,2),offset=8)
        k=m.rope(k.reshape(2,5,2,4).transpose(1,2),offset=8)
        vr=v.reshape(2,5,2,4).transpose(1,2)
        wrong,_=repeat_reference(q,k,m.rope(vr,offset=8))
        wrong=wrong.transpose(1,2).reshape(2,5,16) @ m.out_weight.T
        self.assertGreater((wrong-y).abs().max().item(),1e-3)

    def test_mha_exact_parameters_and_output(self):
        base=RoPECausalMultiHeadAttention(16,4,dtype=torch.float64)
        m=GQACausalAttention(16,4,4,dtype=torch.float64)
        x=random_tensor((2,5,16))
        mask=torch.tensor([[True,False,True,True,True],[False]*5])
        for a,b in zip(m(x,valid_mask=mask,offset=3),base(x,valid_mask=mask,offset=3)):
            self.assertTrue(torch.equal(a,b))

    def test_common_offset_invariance(self):
        m=GQACausalAttention(16,4,2,dtype=torch.float64)
        x=random_tensor((2,5,16))
        for a,b in zip(m(x,offset=0),m(x,offset=37)):
            torch.testing.assert_close(a,b,atol=5e-13,rtol=5e-13)

    def test_pad_outputs_and_invariance(self):
        m=GQACausalAttention(16,4,2,dtype=torch.float64)
        x=random_tensor((2,5,16))
        mask=torch.tensor([[True,False,True,True,False],[False]*5])
        a,w=m(x,valid_mask=mask)
        x[~mask] += 400
        b,u=m(x,valid_mask=mask)
        self.assertEqual(a[~mask].count_nonzero().item(),0)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(w,u))

    def test_module_gradients_match_explicit_repeat(self):
        m=GQACausalAttention(16,4,2,dtype=torch.float64)
        x=random_tensor((2,5,16)).requires_grad_()
        y,w=m(x,offset=4)
        gy=random_tensor(y.shape,seed=19)
        gw=random_tensor(w.shape,seed=20)
        (y*gy).sum().add((w*gw).sum()).backward()
        x2=x.detach().clone().requires_grad_()
        a=GQACausalAttention(16,4,2,dtype=torch.float64)
        q,k,v=a.qkv(x2)
        q=a.rope(q.reshape(2,5,4,4).transpose(1,2),offset=4)
        k=a.rope(k.reshape(2,5,2,4).transpose(1,2),offset=4)
        c,p=repeat_reference(q,k,v.reshape(2,5,2,4).transpose(1,2))
        z=c.transpose(1,2).reshape(2,5,16) @ a.out_weight.T
        (z*gy).sum().add((p*gw).sum()).backward()
        torch.testing.assert_close(x.grad,x2.grad,atol=1e-12,rtol=1e-12)
        for (nm,u),(na,v) in zip(m.named_parameters(),a.named_parameters()):
            self.assertEqual(nm,na)
            torch.testing.assert_close(u.grad,v.grad,atol=1e-12,rtol=1e-12)

    def test_low_dtypes_and_finite_backward(self):
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                m=GQACausalAttention(16,4,2,dtype=dtype)
                x=random_tensor((2,5,16),dtype=torch.float32).to(dtype).requires_grad_()
                a,b=m(x,offset=3)
                self.assertEqual(a.dtype,dtype)
                self.assertEqual(b.dtype,dtype)
                (a.float().square().mean()+b.float().square().mean()).backward()
                self.assertTrue(x.grad.isfinite().all())
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))

    def test_invalid_kv_head_count(self):
        for h in (0,-1,3,8,True,2.0):
            with self.subTest(h=h),self.assertRaises(ValueError):
                GQACausalAttention(16,4,h)

    def test_invalid_query_head_count(self):
        for h in (0,-1,True,4.0):
            with self.subTest(h=h),self.assertRaises(ValueError):
                GQACausalAttention(16,h,1)

    def test_head_dim_must_be_even(self):
        with self.assertRaises(ValueError):
            GQACausalAttention(12,4,2)

    def test_reject_bad_projection_width_and_dtype(self):
        m=GQACausalAttention(16,4,2,dtype=torch.float64)
        with self.assertRaisesRegex(ValueError,"last dimension"):
            m(random_tensor((2,5,8)))
        with self.assertRaises(TypeError):
            m(random_tensor((2,5,16),dtype=torch.float32))

    def test_nonfinite_parameter_detected(self):
        m=GQACausalAttention(16,4,2,dtype=torch.float64)
        with torch.no_grad():
            m.qkv.k_weight[0,0] = float("nan")
        with self.assertRaisesRegex(ValueError,"k_weight"):
            m(random_tensor((2,5,16)))

    def test_offset_bounds(self):
        m=GQACausalAttention(16,4,2,max_context=8,dtype=torch.float64)
        x=random_tensor((2,5,16))
        m(x,offset=3)
        for offset in (4,-1,True,2.5):
            with self.subTest(offset=offset),self.assertRaises(ValueError):
                m(x,offset=offset)


class TestGQADecoder(unittest.TestCase):
    @staticmethod
    def config():
        return ClassicalConfig(vocab_size=259,max_context=8,embedding_dim=16,
                               num_heads=4,hidden_dim=24,num_layers=2,pad_id=256)

    def test_default_model_counts(self):
        for hkv,n in [(4,197568),(2,189376),(1,185280)]:
            with self.subTest(hkv=hkv):
                m=GQADecoderLM(ClassicalConfig(),num_kv_heads=hkv)
                self.assertEqual(m.expected_parameter_count,n)
                self.assertEqual(sum(p.numel() for p in m.parameters()),n)

    def test_arbitrary_model_count(self):
        cfg=ClassicalConfig(259,8,24,6,20,3,256)
        baseline=RoPEDecoderLM(cfg)
        m=GQADecoderLM(cfg,num_kv_heads=3)
        expected=baseline.expected_parameter_count - 2*3*24*(24-3*4)
        self.assertEqual(m.expected_parameter_count,expected)
        self.assertEqual(sum(p.numel() for p in m.parameters()),expected)

    def test_parameter_alignment(self):
        cfg=self.config()
        model=GQADecoderLM(cfg,seed=76)
        baseline=RoPEDecoderLM(cfg,seed=76)
        original=dict(baseline.named_parameters())
        self.assertEqual(set(dict(model.named_parameters())),set(original))
        for name,p in model.named_parameters():
            if p.shape == original[name].shape:
                self.assertTrue(torch.equal(p,original[name]),name)
            else:
                self.assertTrue(name.endswith("k_weight") or name.endswith("v_weight"),name)
                expected=original[name].reshape(4,4,16)[::2].reshape(8,16)
                self.assertTrue(torch.equal(expected,p),name)

    def test_no_absolute_position_or_extra_parameters(self):
        m=GQADecoderLM(self.config())
        self.assertFalse(hasattr(m,"position_weight"))
        self.assertFalse(any("position_weight" in n for n in m.state_dict()))
        self.assertEqual(set(m.state_dict()),set(dict(m.named_parameters())))

    def test_mha_matches_ch13_decoder_exactly(self):
        c=self.config()
        original=RoPEDecoderLM(c,dtype=torch.float64,seed=13)
        m=GQADecoderLM(c,num_kv_heads=4,dtype=torch.float64,seed=13)
        ids=torch.tensor([[3,5,9,256],[2,4,1,7]])
        self.assertTrue(torch.equal(original(ids),m(ids)))
        for name,p in m.named_parameters():
            self.assertTrue(torch.equal(p,dict(original.named_parameters())[name]),name)

    def test_global_rng_unchanged(self):
        rng=torch.random.get_rng_state().clone()
        GQADecoderLM(self.config())
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_gqa_rope_norm_types_in_every_block(self):
        c=self.config()
        m=GQADecoderLM(c,base=200)
        self.assertIsInstance(m.final_norm,RMSNorm)
        for block in m.blocks:
            self.assertIsInstance(block.norm1,RMSNorm)
            self.assertIsInstance(block.norm2,RMSNorm)
            self.assertIsInstance(block.attention,GQACausalAttention)
            self.assertEqual(block.attention.num_kv_heads,2)
            self.assertEqual(block.attention.rope.base,200)

    def test_pad_shape_dtype_and_mqa(self):
        c=self.config()
        ids=torch.tensor([[3,256,7,2],[256,256,256,256]])
        for h in (1,2,4):
            with self.subTest(h=h):
                m=GQADecoderLM(c,num_kv_heads=h,dtype=torch.float64)
                out=m(ids)
                self.assertEqual(out.shape,(2,4,259))
                self.assertEqual(out.dtype,torch.float64)
                self.assertTrue(out.isfinite().all())
                self.assertEqual(out[ids==256].count_nonzero(),0)

    def test_prefix_causality(self):
        m=GQADecoderLM(self.config(),dtype=torch.float64)
        a=torch.tensor([[3,0,9,12,15,7]])
        b=torch.tensor([[3,0,9,1,8,14]])
        torch.testing.assert_close(m(a)[:,:3],m(b)[:,:3],atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(m(a[:,:3]),m(b)[:,:3],atol=1e-12,rtol=1e-12)

    def test_left_pad_translation_invariance(self):
        m=GQADecoderLM(self.config(),dtype=torch.float64)
        a=torch.tensor([[3,0,9]])
        b=torch.tensor([[256,256,3,0,9]])
        torch.testing.assert_close(m(a),m(b)[:,2:],atol=1e-12,rtol=1e-12)

    def test_all_model_gradients(self):
        m=GQADecoderLM(self.config(),dtype=torch.float64)
        ids=torch.tensor([[3,5,9,256],[2,4,1,7]])
        m(ids).square().mean().backward()
        for name,p in m.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())
                self.assertGreater(p.grad.count_nonzero().item(),0)
        self.assertEqual(m.token_embedding.weight.grad[256].count_nonzero(),0)

    def test_training_step(self):
        m=GQADecoderLM(self.config())
        batch=collate_content_ids([[0,1,2],[2,3]],vocab_size=259,max_context=8)
        before=evaluate_classical(m,[batch])
        p0=m.blocks[0].attention.qkv.k_weight.detach().clone()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3,foreach=False,fused=False)
        report=train_classical_epoch(m,[batch],opt,gradient_clip=1.)
        after=evaluate_classical(m,[batch])
        self.assertEqual(report["optimizer_steps"],1)
        self.assertFalse(torch.equal(p0,m.blocks[0].attention.qkv.k_weight))
        self.assertTrue(math.isfinite(before["mean_nll"]) and math.isfinite(after["mean_nll"]))

    def test_reject_mask_mismatch(self):
        m=GQADecoderLM(self.config())
        with self.assertRaisesRegex(ValueError,"must equal"):
            m(torch.tensor([[3,256,4]]),valid_mask=torch.ones(1,3,dtype=torch.bool))

    def test_reject_context_overflow_and_offset(self):
        m=GQADecoderLM(self.config())
        with self.assertRaisesRegex(ValueError,"max_context"):
            m(torch.zeros(1,9,dtype=torch.long))
        with self.assertRaises(TypeError):
            m(torch.tensor([[1,2]]),offset=1)

    def test_incompatible_mha_state_dict(self):
        c=self.config()
        baseline=RoPEDecoderLM(c)
        m=GQADecoderLM(c)
        with self.assertRaises(RuntimeError):
            m.load_state_dict(baseline.state_dict(),strict=True)

    def test_compatible_mha_state_dict(self):
        c=self.config()
        baseline=RoPEDecoderLM(c,seed=1)
        m=GQADecoderLM(c,num_kv_heads=4,seed=2)
        m.load_state_dict(baseline.state_dict(),strict=True)
        x=torch.tensor([[1,3,5,256]])
        self.assertTrue(torch.equal(baseline(x),m(x)))

    def test_invalid_model_kv_heads(self):
        for h in (0,-1,3,5,True,2.0):
            with self.subTest(h=h),self.assertRaises(ValueError):
                GQADecoderLM(self.config(),num_kv_heads=h)


if __name__ == "__main__":
    unittest.main()
