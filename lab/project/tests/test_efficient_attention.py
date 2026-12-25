"""CH17 tests: we check the outputs and gradients of the paths, not just the shapes."""
from dataclasses import replace
import math
from pathlib import Path
from unittest import TestCase, mock

import torch
from torch.nn import functional as F

from arabic_llm import efficient_attention as ea
from arabic_llm.efficient_attention import (
    BACKENDS, blockwise_grouped_causal_attention, efficient_grouped_causal_attention,
    sdpa_grouped_causal_attention,
)
from arabic_llm.efficient_decoder import EfficientDecoderLM, EfficientGQACausalAttention
from arabic_llm.gqa_attention import GQACausalAttention, grouped_causal_scaled_dot_product_attention
from arabic_llm.model_config import ModelConfig
from arabic_llm.modern_decoder import ModernDecoderLM

PATH = Path(__file__).resolve().parents[1]
FAST_BACKENDS = tuple(x for x in BACKENDS if x != "reference")
PAD = 256


def inputs(b=2, hq=6, hkv=2, t=7, dh=4, dv=3, dtype=torch.float64, seed=123):
    gen = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(s, dtype=dtype, generator=gen) for s in (
        (b, hq, t, dh), (b, hkv, t, dh), (b, hkv, t, dv),
    ))


def mask_pattern(t=7):
    return torch.tensor([[i % 3 != 0 for i in range(t)], [False] * t])


def independent_scalar(q, k, v, mask):
    """A reference computation with Python loops and math.exp, without GQA or SDPA."""
    b, hq, t, dh = q.shape
    g = hq // k.size(1)
    y = torch.zeros((b, hq, t, v.size(-1)), dtype=q.dtype)
    for bi in range(b):
        for hi in range(hq):
            kv = hi // g
            for qi in range(t):
                if mask is not None and not mask[bi, qi]:
                    continue
                keys = [ki for ki in range(qi+1) if mask is None or mask[bi,ki]]
                scores = [sum(float(q[bi,hi,qi,d])*float(k[bi,kv,ki,d])
                              for d in range(dh))/math.sqrt(dh) for ki in keys]
                if not scores:
                    continue
                m = max(scores)
                p = [math.exp(s-m) for s in scores]
                den = sum(p)
                y[bi,hi,qi] = sum(w/den*v[bi,kv,ki] for w,ki in zip(p,keys))
    return y


class FunctionalAttentionTests(TestCase):
    def assertClose(self, a, b, dtype=torch.float64):
        tol = {torch.float64: 3e-12, torch.float32: 3e-5,
               torch.bfloat16: 2e-2, torch.float16: 3e-3}[dtype]
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def _parity(self, backend, *, dtype=torch.float64, valid=None, block_size=3, **kwargs):
        q,k,v = (x.requires_grad_() for x in inputs(dtype=dtype, **kwargs))
        y_ref, _ = grouped_causal_scaled_dot_product_attention(q,k,v,valid_mask=valid)
        y = efficient_grouped_causal_attention(q,k,v,valid_mask=valid,backend=backend,
                                               block_size=block_size)
        self.assertEqual(y.shape, (q.size(0),q.size(1),q.size(2),v.size(-1)))
        self.assertEqual(y.dtype, dtype)
        self.assertClose(y, y_ref, dtype)
        weights = torch.linspace(-1,1,y.numel(),dtype=dtype).reshape_as(y)
        g_ref = torch.autograd.grad((weights*y_ref).sum(), (q,k,v))
        g = torch.autograd.grad((weights*y).sum(), (q,k,v))
        for a,b in zip(g,g_ref):
            self.assertTrue(torch.isfinite(a).all())
            self.assertClose(a,b,dtype)

    def test_scalar_oracle(self):
        q,k,v = inputs(b=2,hq=6,hkv=2,t=5,dv=2)
        valid=mask_pattern(5)
        expected=independent_scalar(q,k,v,valid)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                self.assertClose(efficient_grouped_causal_attention(
                    q,k,v,valid_mask=valid,backend=backend,block_size=2),expected)

    def test_auto_fp64_gradient(self):
        self._parity("sdpa_auto")

    def test_math_fp64_gradient(self):
        self._parity("sdpa_math")

    def test_online_fp64_gradient(self):
        self._parity("online")

    def test_auto_fp32_gradient(self):
        self._parity("sdpa_auto",dtype=torch.float32,valid=mask_pattern())

    def test_math_fp32_gradient(self):
        self._parity("sdpa_math",dtype=torch.float32,valid=mask_pattern())

    def test_online_fp32_gradient(self):
        self._parity("online",dtype=torch.float32,valid=mask_pattern())

    def test_gradient_mha(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._parity(backend,hq=3,hkv=3,valid=mask_pattern())

    def test_gradient_mqa(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._parity(backend,hq=3,hkv=1,valid=mask_pattern())

    def test_gradient_single_token(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._parity(backend,t=1,valid=torch.tensor([[True],[False]]))

    def test_online_partial_tiles_size1(self):
        self._parity("online",block_size=1,valid=mask_pattern())

    def test_online_block_equals_sequence(self):
        self._parity("online",block_size=7,valid=mask_pattern())

    def test_online_block_larger_than_sequence(self):
        self._parity("online",block_size=16,valid=mask_pattern())

    def test_online_nondivisible_blocks(self):
        self._parity("online",block_size=4,valid=mask_pattern())

    def test_fp16_output_and_gradient(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._parity(backend,dtype=torch.float16,valid=mask_pattern())

    def test_bf16_output_and_gradient(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._parity(backend,dtype=torch.bfloat16,valid=mask_pattern())

    def test_autocast_does_not_change_fp32(self):
        q,k,v=inputs(dtype=torch.float32)
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend), torch.autocast("cpu", dtype=torch.bfloat16):
                actual=efficient_grouped_causal_attention(q,k,v,backend=backend,block_size=2)
                expected=grouped_causal_scaled_dot_product_attention(q,k,v)[0]
                self.assertEqual(actual.dtype,torch.float32)
                self.assertClose(actual,expected,torch.float32)

    def test_no_future_influence_forward(self):
        for backend in FAST_BACKENDS:
            q,k,v=inputs()
            a=efficient_grouped_causal_attention(q,k,v,backend=backend,block_size=2)
            q[:,:,4:]+=100
            k[:,:,4:]-=100
            v[:,:,4:]+=100
            b=efficient_grouped_causal_attention(q,k,v,backend=backend,block_size=2)
            self.assertClose(a[:,:,:4],b[:,:,:4])

    def test_no_future_influence_backward(self):
        for backend in FAST_BACKENDS:
            q,k,v=(x.requires_grad_() for x in inputs())
            y=efficient_grouped_causal_attention(q,k,v,backend=backend,block_size=2)
            for grad in torch.autograd.grad(y[:,:,:4].sum(),(q,k,v)):
                self.assertEqual(grad[:,:,4:].count_nonzero().item(),0)

    def test_padding_holes_zero_output_and_gradients(self):
        valid=mask_pattern()
        for backend in FAST_BACKENDS:
            q,k,v=(x.requires_grad_() for x in inputs())
            y=efficient_grouped_causal_attention(q,k,v,valid_mask=valid,backend=backend,
                                                   block_size=2)
            self.assertEqual(y.masked_select(~valid[:,None,:,None]).count_nonzero().item(),0)
            grads=torch.autograd.grad(y.sum(),(q,k,v))
            for a in grads:
                self.assertEqual(a.masked_select(~valid[:,None,:,None]).count_nonzero().item(),0)

    def test_all_masked_batch_backward(self):
        for backend in FAST_BACKENDS:
            q,k,v=(x.requires_grad_() for x in inputs())
            y=efficient_grouped_causal_attention(q,k,v,
                valid_mask=torch.zeros(2,7,dtype=torch.bool),backend=backend,block_size=3)
            self.assertEqual(y.count_nonzero().item(),0)
            for a in torch.autograd.grad(y.sum(),(q,k,v)):
                self.assertTrue(torch.isfinite(a).all())
                self.assertEqual(a.count_nonzero().item(),0)

    def test_masked_input_values_do_not_affect_output(self):
        valid=mask_pattern()
        for backend in FAST_BACKENDS:
            q,k,v=inputs()
            a=efficient_grouped_causal_attention(q,k,v,valid_mask=valid,backend=backend)
            k.masked_fill_(~valid[:,None,:,None],1300.0)
            v.masked_fill_(~valid[:,None,:,None],-1300.0)
            b=efficient_grouped_causal_attention(q,k,v,valid_mask=valid,backend=backend)
            self.assertClose(a,b)

    def test_online_all_negative_scores_no_underflow_from_zero_initial_m(self):
        q=torch.full((1,4,5,2),100.0,dtype=torch.float64)
        k=-torch.arange(1,6,dtype=q.dtype)[None,None,:,None].expand(1,2,5,2)*10
        v=torch.arange(30,dtype=q.dtype).reshape(1,2,5,3)
        self.assertClose(blockwise_grouped_causal_attention(q,k,v,block_size=2),
                         grouped_causal_scaled_dot_product_attention(q,k,v)[0])

    def test_online_late_block_raises_max(self):
        q=torch.ones((1,2,5,2),dtype=torch.float64)*100
        k=torch.arange(1,6,dtype=q.dtype)[None,None,:,None].expand(1,1,5,2)*100
        v=torch.arange(15,dtype=q.dtype).reshape(1,1,5,3)
        self.assertClose(blockwise_grouped_causal_attention(q,k,v,block_size=2),
                         grouped_causal_scaled_dot_product_attention(q,k,v)[0])

    def test_online_equal_scores_gradients(self):
        q=torch.ones((1,4,5,2),dtype=torch.float64,requires_grad=True)
        k=torch.zeros((1,2,5,2),dtype=torch.float64,requires_grad=True)
        v=torch.randn((1,2,5,4),dtype=torch.float64,requires_grad=True)
        a, _ = grouped_causal_scaled_dot_product_attention(q,k,v)
        b=blockwise_grouped_causal_attention(q,k,v,block_size=3)
        self.assertClose(a,b)
        for x,y in zip(torch.autograd.grad(a.square().sum(),(q,k,v)),
                       torch.autograd.grad(b.square().sum(),(q,k,v))):
            self.assertClose(x,y)

    def test_online_autograd_gradcheck(self):
        q,k,v=(x.requires_grad_() for x in inputs(b=1,hq=2,hkv=1,t=4,dh=2,dv=1))
        self.assertTrue(torch.autograd.gradcheck(
            lambda a,b,c: blockwise_grouped_causal_attention(a,b,c,
                valid_mask=torch.tensor([[False,True,False,True]]),block_size=2),
            (q,k,v),eps=1e-6,atol=1e-6,rtol=1e-4,
        ))

    def test_sdpa_causal_flag_for_absent_mask(self):
        q,k,v=inputs(dv=4)
        with mock.patch.object(F, "scaled_dot_product_attention",
                               wraps=F.scaled_dot_product_attention) as kernel:
            sdpa_grouped_causal_attention(q,k,v)
        self.assertIsNone(kernel.call_args.kwargs["attn_mask"])
        self.assertIs(kernel.call_args.kwargs["is_causal"],True)
        self.assertEqual(kernel.call_args.kwargs["dropout_p"],0.0)
        torch.testing.assert_close(kernel.call_args.args[1],k.repeat_interleave(3,dim=1))

    def test_sdpa_causal_flag_for_all_valid(self):
        q,k,v=inputs()
        with mock.patch.object(F,"scaled_dot_product_attention",
                               wraps=F.scaled_dot_product_attention) as kernel:
            sdpa_grouped_causal_attention(q,k,v,valid_mask=torch.ones(2,7,dtype=torch.bool))
        self.assertIsNone(kernel.call_args.kwargs["attn_mask"])
        self.assertIs(kernel.call_args.kwargs["is_causal"],True)

    def test_sdpa_padded_mask_and_dummy_rows(self):
        q,k,v=inputs()
        valid=mask_pattern()
        with mock.patch.object(F,"scaled_dot_product_attention",
                               wraps=F.scaled_dot_product_attention) as kernel:
            sdpa_grouped_causal_attention(q,k,v,valid_mask=valid)
        attn=kernel.call_args.kwargs["attn_mask"]
        self.assertIs(kernel.call_args.kwargs["is_causal"],False)
        self.assertEqual(attn.shape,(2,1,7,7))
        self.assertEqual(attn.dtype,torch.bool)
        # each valid query restricts its view to earlier valid keys or itself.
        ii=torch.arange(7)
        expected=valid[:,None,:,None] & valid[:,None,None,:] & (ii[:,None]>=ii[None,:])
        expected |= (~valid[:,None,:,None]) & (ii==0)
        self.assertTrue(torch.equal(attn,expected))
        self.assertTrue(attn.any(dim=-1).all())

    def test_online_small_score_tiles_and_future_tile_skip(self):
        q,k,v=inputs(t=13)
        c=3
        observed=[]
        real=ea._require_finite
        def record(x,name):
            if name == "tile dot products":
                observed.append(tuple(x.shape))
            real(x,name)
        with mock.patch.object(ea,"_require_finite",side_effect=record):
            blockwise_grouped_causal_attention(q,k,v,block_size=c)
        # 5 query blocks, each seeing a growing number of key blocks.
        self.assertEqual(len(observed),15)
        for b,hkv,g_times_q,k in observed:
            self.assertEqual((b,hkv),(2,2))
            self.assertLessEqual(g_times_q,3*c)
            self.assertLessEqual(k,c)
        self.assertNotIn((2,6,13,13),observed)

    def test_reject_invalid_backends_and_block_size(self):
        q,k,v=inputs()
        for backend in ("bad",True,None,5):
            with self.assertRaises(ValueError):
                efficient_grouped_causal_attention(q,k,v,backend=backend)
        for backend in ("sdpa_auto","flash",None,False):
            with self.assertRaises(ValueError):
                sdpa_grouped_causal_attention(q,k,v,backend=backend)
        for block_size in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                blockwise_grouped_causal_attention(q,k,v,block_size=block_size)
            with self.assertRaises(ValueError):
                efficient_grouped_causal_attention(q,k,v,block_size=block_size)

    def test_reject_head_and_shape_mismatch(self):
        q,k,v=inputs()
        for backend in FAST_BACKENDS:
            for a,b,c in ((q[:,:5],k,v),(q,k[:,:,:3],v),(q,k,v[:,:1]),(q,k[:,:,:,:2],v)):
                with self.assertRaises(ValueError):
                    efficient_grouped_causal_attention(a,b,c,backend=backend)

    def test_reject_dtype_mismatch_and_bad_rank(self):
        q,k,v=inputs()
        for backend in FAST_BACKENDS:
            with self.assertRaises(TypeError):
                efficient_grouped_causal_attention(q,k.float(),v,backend=backend)
            with self.assertRaises(TypeError):
                efficient_grouped_causal_attention(q.long(),k,v,backend=backend)
            with self.assertRaises(ValueError):
                efficient_grouped_causal_attention(q[0],k,v,backend=backend)

    def test_reject_nonfinite(self):
        q,k,v=inputs()
        for backend in FAST_BACKENDS:
            for bad in (float("inf"),float("nan"),float("-inf")):
                copy=q.clone()
                copy[0,0,0,0]=bad
                with self.assertRaises(ValueError):
                    efficient_grouped_causal_attention(copy,k,v,backend=backend)

    def test_reject_invalid_validity_mask(self):
        q,k,v=inputs()
        for backend in FAST_BACKENDS:
            with self.assertRaises(TypeError):
                efficient_grouped_causal_attention(q,k,v,valid_mask=torch.zeros(2,7),backend=backend)
            with self.assertRaises(ValueError):
                efficient_grouped_causal_attention(q,k,v,valid_mask=torch.zeros(2,6,dtype=torch.bool),
                                                   backend=backend)


class IntegratedDecoderTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=ModelConfig.from_json(PATH/"configs/model/tiny_frozen.json")
        cls.ids=torch.tensor([[12,PAD,34,56,78],[PAD]*5])

    def _models(self,backend,*,dtype=torch.float64,tied=True):
        config=replace(self.config,tie_embeddings=tied)
        reference=ModernDecoderLM(config,dtype=dtype)
        optimized=EfficientDecoderLM(config,dtype=dtype,backend=backend,block_size=2)
        return reference,optimized

    def test_exact_state_keys_and_init_for_all_backends(self):
        for backend in BACKENDS:
            for tied in (True,False):
                with self.subTest(backend=backend,tied=tied):
                    ref,opt=self._models(backend,tied=tied)
                    self.assertEqual(list(ref.state_dict()),list(opt.state_dict()))
                    self.assertTrue(all(torch.equal(v,opt.state_dict()[k])
                                        for k,v in ref.state_dict().items()))
                    self.assertEqual(opt.expected_parameter_count,sum(p.numel() for p in opt.parameters()))
                    self.assertEqual(len(list(opt.parameters())),len(list(ref.parameters())))
                    if tied:
                        self.assertIs(opt.lm_head_weight,opt.token_embedding.weight)
                    else:
                        self.assertIsNot(opt.lm_head_weight,opt.token_embedding.weight)

    def test_state_dict_strict_round_trip_and_weight_identity(self):
        ref,opt=self._models("sdpa_math")
        self.assertEqual(opt.load_state_dict(ref.state_dict(),strict=True).missing_keys,[])
        self.assertEqual(ref.load_state_dict(opt.state_dict(),strict=True).unexpected_keys,[])
        self.assertIs(opt.token_embedding.weight,opt.lm_head_weight)

    def test_backend_selection_does_not_change_parameters(self):
        _,model=self._models("reference")
        before={name:id(param) for name,param in model.named_parameters()}
        for backend in BACKENDS:
            model.set_attention_backend(backend,block_size=3)
            self.assertEqual(model.backend,backend)
            self.assertTrue(all(block.attention.backend==backend and block.attention.block_size==3
                                for block in model.blocks))
            self.assertEqual(before,{name:id(param) for name,param in model.named_parameters()})

    def _forward_backward(self,backend,dtype=torch.float64,tied=True):
        ref,opt=self._models(backend,dtype=dtype,tied=tied)
        tol=2e-10 if dtype==torch.float64 else 1e-4
        a,b=ref(self.ids),opt(self.ids)
        torch.testing.assert_close(a,b,atol=tol,rtol=tol)
        self.assertEqual(b.shape,(2,5,self.config.vocab_size))
        self.assertEqual(b.masked_select(self.ids.eq(PAD)[...,None]).count_nonzero().item(),0)
        grad=torch.linspace(-0.25,0.25,a.numel(),dtype=dtype).reshape_as(a)
        (a*grad).sum().backward()
        (b*grad).sum().backward()
        for (name,p),(other,q) in zip(ref.named_parameters(),opt.named_parameters()):
            self.assertEqual(name,other)
            self.assertTrue(torch.isfinite(q.grad).all(),name)
            torch.testing.assert_close(p.grad,q.grad,rtol=tol,atol=tol,msg=name)

    def test_auto_model_fp64(self):
        self._forward_backward("sdpa_auto")

    def test_math_model_fp64(self):
        self._forward_backward("sdpa_math")

    def test_online_model_fp64(self):
        self._forward_backward("online")

    def test_auto_model_fp32(self):
        self._forward_backward("sdpa_auto",torch.float32)

    def test_math_model_fp32(self):
        self._forward_backward("sdpa_math",torch.float32)

    def test_online_model_fp32(self):
        self._forward_backward("online",torch.float32)

    def test_untied_model(self):
        for backend in FAST_BACKENDS:
            with self.subTest(backend=backend):
                self._forward_backward(backend,tied=False)

    def test_model_full_prefix_causality(self):
        ids=torch.tensor([[99,86,12,45,56,78,11]])
        changed=ids.clone()
        changed[:,4:]=torch.tensor([116,127,11])
        for backend in FAST_BACKENDS:
            _,model=self._models(backend)
            torch.testing.assert_close(model(ids)[:,:4],model(changed)[:,:4],rtol=1e-12,atol=1e-12)

    def test_wrapper_offset_matches_reference(self):
        reference=GQACausalAttention(16,4,2,32,dtype=torch.float64)
        x=torch.randn(2,7,16,dtype=torch.float64)
        mask=mask_pattern()
        expected,weights=reference(x,valid_mask=mask,offset=5)
        self.assertEqual(weights.shape,(2,4,7,7))
        for backend in FAST_BACKENDS:
            m=EfficientGQACausalAttention(reference,backend=backend,block_size=3)
            actual,view=m(x,valid_mask=mask,offset=5)
            torch.testing.assert_close(expected,actual,rtol=1e-12,atol=1e-12)
            self.assertIsNone(view)
            self.assertIs(m.out_weight,reference.out_weight)
            self.assertIs(m.qkv,reference.qkv)
        with self.assertRaises(ValueError):
            m(x,offset=30)

    def test_model_rejects_wrong_validity_and_context(self):
        _,m=self._models("online")
        with self.assertRaises(ValueError):
            m(self.ids,valid_mask=torch.ones_like(self.ids,dtype=torch.bool))
        with self.assertRaises(ValueError):
            m(torch.ones((1,self.config.context_length+1),dtype=torch.long))

    def test_invalid_backend_block_change_is_atomic(self):
        _,m=self._models("reference")
        for bad in ("none",True):
            with self.assertRaises(ValueError):
                m.set_attention_backend(bad)
            self.assertEqual(m.backend,"reference")
        with self.assertRaises(ValueError):
            m.set_attention_backend("online",block_size=0)
        self.assertEqual(m.backend,"reference")
