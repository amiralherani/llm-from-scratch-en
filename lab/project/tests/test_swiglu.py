"""CH15: checking SiLU/SwiGLU against the equations, the reference and training integration."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from arabic_llm.classical_decoder import ClassicalConfig
from arabic_llm.feedforward import FeedForward
from arabic_llm.gqa_decoder import GQADecoderLM
from arabic_llm.swiglu import SwiGLUFeedForward, matched_swiglu_hidden_dim, silu
from arabic_llm.swiglu_decoder import SwiGLUDecoderLM


def random_tensor(shape, dtype=torch.float64, seed=17):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def scalar_sigmoid(x):
    if x >= 0:
        return 1.0 / (1 + math.exp(-x))
    z = math.exp(x)
    return z / (1 + z)


def reference(m, x, mask=None):
    wt = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype

    def linear(x, name):
        b = getattr(m, f"{name}_bias")
        return F.linear(x, getattr(m, f"{name}_weight").to(wt), None if b is None else b.to(wt))

    xw = x.to(wt)
    y = linear(F.silu(linear(xw, "gate")) * linear(xw, "up"), "down")
    if mask is not None:
        y = y.masked_fill(~mask.unsqueeze(-1), 0.0)
    return y.to(x.dtype)


class WidthTests(unittest.TestCase):
    def test_default_width_and_count(self):
        h = matched_swiglu_hidden_dim(64, 256)
        self.assertEqual(h, 170)
        self.assertEqual(2 * 64 * 256 + 256 + 64, 33088)
        self.assertEqual(3 * 64 * h + 2 * h + 64, 33044)

    def test_exact_match_without_bias(self):
        self.assertEqual(matched_swiglu_hidden_dim(16, 12, bias=False), 8)

    def test_tie_smaller(self):
        # d=2,bias=True => numerator 5*f denominator 8; f=4 -> h=2.5
        self.assertEqual(matched_swiglu_hidden_dim(2, 4), 2)
        self.assertEqual(matched_swiglu_hidden_dim(2, 12), 7)

    def test_width_minimum(self):
        self.assertEqual(matched_swiglu_hidden_dim(1, 1), 1)

    def test_exact_integer_arithmetic_large(self):
        f = 2**54 + 3
        h = matched_swiglu_hidden_dim(64, f)
        p0, p1 = 129 * f, 194 * h
        self.assertLessEqual(abs(p0 - p1), abs(p0 - 194 * (h + 1)))
        self.assertLessEqual(abs(p0 - p1), abs(p0 - 194 * (h - 1)))

    def test_minimal_absolute_budget_error(self):
        for d in (1, 2, 7, 64):
            for f in range(1, 34):
                for b in (False, True):
                    target = (2*d+int(b))*f
                    unit = 3*d+2*int(b)
                    h = matched_swiglu_hidden_dim(d, f, bias=b)
                    brute = min(range(1, 2*f+1), key=lambda n: (abs(unit*n-target), n))
                    self.assertEqual(h, brute)

    def test_invalid_width(self):
        for bad in (0, -1, True, 1.5, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    matched_swiglu_hidden_dim(bad, 16)
                with self.assertRaises(ValueError):
                    matched_swiglu_hidden_dim(16, bad)
        with self.assertRaises(ValueError):
            matched_swiglu_hidden_dim(16, 32, bias=1)


class SiluTests(unittest.TestCase):
    def test_scalar_reference(self):
        x = torch.tensor([-740., -80., -10., -4., -1., 0., 1., 4., 80., 740.],dtype=torch.float64)
        r = torch.tensor([v * scalar_sigmoid(v) for v in x.tolist()], dtype=x.dtype)
        # the very small negative end may vanish to zero because of sigmoid's limits.
        torch.testing.assert_close(silu(x), r, atol=1e-14, rtol=1e-13)

    def test_scalar_zero_and_derivative(self):
        x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        y = silu(x)
        self.assertEqual(y.shape, torch.Size())
        y.backward()
        self.assertEqual(y.item(), 0.)
        self.assertEqual(x.grad.item(), 0.5)

    def test_analytic_derivative(self):
        x = torch.linspace(-12, 12, 101, dtype=torch.float64, requires_grad=True)
        g = random_tensor(x.shape)
        got = torch.autograd.grad((silu(x)*g).sum(), x)[0]
        r = []
        for a, b in zip(x.tolist(),g.tolist()):
            s = scalar_sigmoid(a)
            r.append(b * (s + a*s*(1-s)))
        torch.testing.assert_close(got, torch.tensor(r,dtype=x.dtype),atol=2e-14,rtol=1e-13)

    def _parity(self, dtype, tolerance):
        x = torch.linspace(-30, 30, 801, dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        probe = random_tensor(x.shape, dtype)
        out = silu(x)
        ref = F.silu(xr)
        g = torch.autograd.grad((out*probe).sum(), x)[0]
        gr = torch.autograd.grad((ref*probe).sum(), xr)[0]
        torch.testing.assert_close(out, ref, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(g, gr, atol=tolerance, rtol=tolerance)

    def test_reference_fp64(self):
        self._parity(torch.float64,1e-12)

    def test_reference_fp32(self):
        self._parity(torch.float32,3e-6)

    def test_gradcheck(self):
        x = random_tensor((2,3,4)).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(silu, (x,), eps=1e-6, atol=1e-6, rtol=1e-5))

    def _extreme(self, dtype):
        bound = torch.finfo(dtype).max
        x = torch.tensor([-bound,bound],dtype=dtype,requires_grad=True)
        y = silu(x)
        y.sum().backward()
        torch.testing.assert_close(y,torch.tensor([0.,bound],dtype=dtype),atol=0,rtol=0)
        torch.testing.assert_close(x.grad,torch.tensor([0.,1.],dtype=dtype),atol=0,rtol=0)

    def test_extreme_fp32(self):
        self._extreme(torch.float32)

    def test_extreme_fp64(self):
        self._extreme(torch.float64)

    def _low(self,dtype):
        x = random_tensor((2,3,4),dtype=dtype).requires_grad_()
        xr = x.detach().float().requires_grad_()
        y,yr = silu(x),silu(xr)
        self.assertEqual(y.dtype,dtype)
        torch.testing.assert_close(y,yr.to(dtype),rtol=0,atol=0)
        y.sum().backward()
        yr.sum().backward()
        torch.testing.assert_close(x.grad,xr.grad.to(dtype),atol=0,rtol=0)

    def test_fp16_widening(self):
        self._low(torch.float16)

    def test_bf16_widening(self):
        self._low(torch.bfloat16)

    def test_autocast_inactive(self):
        x = random_tensor((2,3,4),torch.float32)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            out = silu(x)
        torch.testing.assert_close(out,silu(x),rtol=0,atol=0)

    def test_noncontiguous_arbitrary_rank(self):
        x = random_tensor((2,3,4,5)).transpose(1,2)
        self.assertFalse(x.is_contiguous())
        torch.testing.assert_close(silu(x),silu(x.contiguous()))

    def test_not_builtin_silu(self):
        with patch("torch.nn.functional.silu",side_effect=AssertionError("built-in SiLU called")):
            self.assertEqual(silu(torch.zeros(1)).item(),0.)

    def test_reject_bad_types(self):
        for x in (None, [], torch.ones(2,dtype=torch.int64),torch.ones(1,dtype=torch.complex64)):
            with self.assertRaises(TypeError):
                silu(x)

    def test_reject_bad_values(self):
        for x in (torch.empty(0),torch.tensor(float("nan")),torch.tensor(float("inf")),
                  torch.tensor(-float("inf")),torch.ones(1,device="meta"),torch.eye(2).to_sparse()):
            with self.assertRaises(ValueError):
                silu(x)


class FeedForwardTests(unittest.TestCase):
    def test_dims_bias_and_count(self):
        for b,count in ((True,33044),(False,32640)):
            m = SwiGLUFeedForward(64,170,bias=b)
            self.assertEqual(m.up_weight.shape,(170,64))
            self.assertEqual(m.gate_weight.shape,(170,64))
            self.assertEqual(m.down_weight.shape,(64,170))
            for name,n in (("up",170),("gate",170),("down",64)):
                bias = getattr(m,f"{name}_bias")
                if b:
                    self.assertEqual(bias.shape,(n,))
                    self.assertEqual(torch.count_nonzero(bias).item(), 0)
                else:
                    self.assertIsNone(bias)
            self.assertEqual(sum(p.numel() for p in m.parameters()),count)
            self.assertEqual(m.expected_parameter_count,count)

    def test_zero_input_zero_bias(self):
        m = SwiGLUFeedForward(8,7)
        self.assertEqual(torch.count_nonzero(m(torch.zeros(1,2,8))).item(),0)

    def test_hand_chosen_gate_and_up(self):
        m = SwiGLUFeedForward(2,1,bias=False,dtype=torch.float64)
        with torch.no_grad():
            m.gate_weight.copy_(torch.tensor([[1.,-1.]],dtype=torch.float64))
            m.up_weight.copy_(torch.tensor([[2.,3.]],dtype=torch.float64))
            m.down_weight.copy_(torch.tensor([[2.],[-1.]],dtype=torch.float64))
        x = torch.tensor([[[1.,2.],[3.,1.]]],dtype=torch.float64)
        z = [-8.0*scalar_sigmoid(-1.), 9.0*2*scalar_sigmoid(2.)]
        r = torch.tensor([[[2*a,-a] for a in z]],dtype=x.dtype)
        torch.testing.assert_close(m(x),r,atol=1e-14,rtol=1e-14)

    def test_scalar_multi_dim_reference(self):
        m = SwiGLUFeedForward(3,4,dtype=torch.float64)
        with torch.no_grad():
            for name in ("gate","up","down"):
                bias = getattr(m,f"{name}_bias")
                bias.copy_(random_tensor(bias.shape,seed=len(name)))
        x = random_tensor((2,3,3))
        ys = []
        for ex in x.tolist():
            ts = []
            for row in ex:
                outputs = {}
                for name in ("gate","up"):
                    weights = getattr(m,f"{name}_weight").tolist()
                    biases = getattr(m,f"{name}_bias").tolist()
                    outputs[name] = [math.fsum(a*b for a,b in zip(w,row))+c for w,c in zip(weights,biases)]
                z = [g*scalar_sigmoid(g)*u for g,u in zip(outputs["gate"],outputs["up"])]
                ts.append([math.fsum(a*b for a,b in zip(w,z))+c for w,c in
                    zip(m.down_weight.tolist(),m.down_bias.tolist())])
            ys.append(ts)
        torch.testing.assert_close(m(x),torch.tensor(ys,dtype=x.dtype),atol=1e-14,rtol=1e-14)

    def _parity(self,dtype,bias,atol,rtol):
        m = SwiGLUFeedForward(6,5,bias=bias,dtype=dtype)
        if bias:
            with torch.no_grad():
                for n in ("gate","up","down"):
                    b = getattr(m,f"{n}_bias")
                    b.copy_(random_tensor(b.shape,dtype,21))
        x = random_tensor((2,4,6),dtype).requires_grad_()
        mask = torch.tensor([[True,True,False,True],[False,True,False,False]])
        dy = random_tensor(x.shape,dtype,27)
        out,ref = m(x,valid_mask=mask),reference(m,x,mask)
        got = torch.autograd.grad((out*dy).sum(),(x,*m.parameters()))
        expected = torch.autograd.grad((ref*dy).sum(),(x,*m.parameters()))
        self.assertEqual(out.dtype,dtype)
        torch.testing.assert_close(out,ref,atol=atol,rtol=rtol)
        for a,b in zip(got,expected):
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a,b,atol=atol,rtol=rtol)

    def test_reference_fp64_bias(self):
        self._parity(torch.float64,True,1e-12,1e-12)

    def test_reference_fp64_no_bias(self):
        self._parity(torch.float64,False,1e-12,1e-12)

    def test_reference_fp32_bias(self):
        self._parity(torch.float32,True,1e-5,1e-5)

    def test_reference_fp32_no_bias(self):
        self._parity(torch.float32,False,1e-5,1e-5)

    def test_reference_fp16(self):
        self._parity(torch.float16,True,3e-3,3e-3)

    def test_reference_bf16(self):
        self._parity(torch.bfloat16,True,2e-2,2e-2)

    def test_autocast_disabled(self):
        m = SwiGLUFeedForward(4,5)
        x = random_tensor((2,3,4),torch.float32)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            y = m(x)
        torch.testing.assert_close(y,m(x),atol=0,rtol=0)

    def test_gradcheck_inputs_and_all_params(self):
        m = SwiGLUFeedForward(2,3,dtype=torch.float64)
        x = random_tensor((1,2,2)).requires_grad_()
        # functional_call makes all of the unit's parameters inputs for the finite difference test.
        names = tuple(n for n,_ in m.named_parameters())
        values = tuple(p for _,p in m.named_parameters())

        def compute(x,*ps):
            return torch.func.functional_call(m,dict(zip(names,ps)),(x,))

        self.assertTrue(torch.autograd.gradcheck(compute,(x,*values),eps=1e-6,atol=1e-6,rtol=1e-5))

    def test_positionwise_invariance(self):
        m = SwiGLUFeedForward(4,7,dtype=torch.float64)
        x = random_tensor((2,3,4))
        src = x.clone()
        src[1,2] += 20
        src[0,1] -= 10
        assert not torch.allclose(m(x)[1,2],m(src)[1,2])
        torch.testing.assert_close(m(x)[0,[0,2]],m(src)[0,[0,2]],rtol=0,atol=0)
        torch.testing.assert_close(m(x)[1,:2],m(src)[1,:2],rtol=0,atol=0)

    def test_mask_with_nonzero_bias_and_grad(self):
        m = SwiGLUFeedForward(3,5,dtype=torch.float64)
        with torch.no_grad():
            for n in ("up","gate","down"):
                getattr(m,f"{n}_bias").fill_(2.)
        x = random_tensor((2,4,3)).requires_grad_()
        mask = torch.tensor([[True,False,True,True],[False,False,True,False]])
        out = m(x,valid_mask=mask)
        self.assertEqual(torch.count_nonzero(out[~mask]).item(),0)
        out.sum().backward()
        self.assertEqual(torch.count_nonzero(x.grad[~mask]).item(),0)
        self.assertEqual(m.down_bias.grad.tolist(),[4.]*3)

    def test_all_masked_zero_grads(self):
        m = SwiGLUFeedForward(3,5,dtype=torch.float64)
        x = random_tensor((2,4,3)).requires_grad_()
        y = m(x,valid_mask=torch.zeros((2,4),dtype=torch.bool))
        y.sum().backward()
        self.assertEqual(torch.count_nonzero(y).item(),0)
        for t in (x,*m.parameters()):
            self.assertIsNotNone(t.grad)
            self.assertEqual(torch.count_nonzero(t.grad).item(),0)

    def test_noncontiguous_input(self):
        m = SwiGLUFeedForward(3,5,dtype=torch.float64)
        x = random_tensor((4,2,3)).transpose(0,1)
        self.assertFalse(x.is_contiguous())
        torch.testing.assert_close(m(x),m(x.contiguous()))

    def test_seed_reproducibility_independent_draws(self):
        a,b,c = [SwiGLUFeedForward(4,7,seed=s,dtype=torch.float64) for s in (12,12,13)]
        for x,y in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(x,y))
            self.assertNotEqual(x.data_ptr(),y.data_ptr())
        self.assertFalse(torch.equal(a.up_weight,c.up_weight))
        self.assertFalse(torch.equal(a.up_weight,a.gate_weight))
        rng = torch.Generator().manual_seed(12)
        for name,dim_in,dim_out in (("up",4,7),("gate",4,7),("down",7,4)):
            r = torch.randn((dim_out,dim_in),generator=rng,dtype=torch.float64).mul_(1/math.sqrt(dim_in))
            self.assertTrue(torch.equal(r,getattr(a,f"{name}_weight")))

    def test_rng_global_unmodified(self):
        old = torch.random.get_rng_state()
        SwiGLUFeedForward(5,6,seed=42)
        self.assertTrue(torch.equal(old,torch.random.get_rng_state()))

    def test_bad_constructor(self):
        for value in (0,-2,True,1.5):
            with self.assertRaises(ValueError):
                SwiGLUFeedForward(value,4)
            with self.assertRaises(ValueError):
                SwiGLUFeedForward(4,value)
        for kw in (dict(bias=1),dict(seed=True),dict(seed=-1),dict(seed=2**63),
                   dict(dtype=torch.int64),dict(device="meta")):
            with self.assertRaises(ValueError):
                SwiGLUFeedForward(4,5,**kw)

    def test_bad_input_type_and_shape(self):
        m = SwiGLUFeedForward(4,5)
        for x in (None,torch.ones(1,2,4,dtype=torch.int64),torch.ones(2,3,4,dtype=torch.float64)):
            with self.assertRaises(TypeError):
                m(x)
        for x in (torch.empty(2,0,4),torch.ones(2,4),torch.ones(1,2,5),
                  torch.ones(1,2,4,device="meta"),torch.ones(1,2,4).to_sparse()):
            with self.assertRaises(ValueError):
                m(x)

    def test_bad_mask(self):
        m = SwiGLUFeedForward(4,5)
        x = torch.ones(1,2,4)
        with self.assertRaises(TypeError):
            m(x,valid_mask=torch.ones(1,2))
        for mask in (torch.ones(2,1,dtype=torch.bool),
                     torch.ones(1,2,dtype=torch.bool,device="meta"),
                     torch.ones(1,2,dtype=torch.bool).to_sparse()):
            with self.assertRaises(ValueError):
                m(x,valid_mask=mask)

    def test_nonfinite_input_or_parameter(self):
        m = SwiGLUFeedForward(4,5)
        x = torch.ones(1,2,4)
        x[0,0,0]=float("nan")
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            m(x)
        x[0,0,0]=1.
        with torch.no_grad():
            m.gate_weight[0,0]=float("inf")
        with self.assertRaisesRegex(ValueError,"gate_weight"):
            m(x)

    def test_parameter_dtype_shape_validation(self):
        m = SwiGLUFeedForward(4,5)
        x = torch.ones(1,2,4)
        m.up_weight = torch.nn.Parameter(torch.ones(5,3))
        with self.assertRaisesRegex(ValueError,"up_weight"):
            m(x)
        m.up_weight=torch.nn.Parameter(torch.ones(5,4,dtype=torch.float64))
        with self.assertRaisesRegex(TypeError,"up_weight"):
            m(x)

    def test_missing_or_unexpected_bias(self):
        x = torch.ones(1,2,4)
        m = SwiGLUFeedForward(4,5,bias=True)
        m.gate_bias = None
        with self.assertRaisesRegex(ValueError,"gate_bias is missing"):
            m(x)
        m = SwiGLUFeedForward(4,5,bias=False)
        m.up_bias = torch.nn.Parameter(torch.ones(5))
        with self.assertRaisesRegex(ValueError,"unexpected up_bias"):
            m(x)

    def test_projection_overflow(self):
        m = SwiGLUFeedForward(2,1,bias=False)
        with torch.no_grad():
            m.up_weight.fill_(torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError,"FFN up projection"):
            m(torch.ones(1,1,2))

    def test_gated_product_overflow(self):
        m = SwiGLUFeedForward(1,1,bias=False)
        with torch.no_grad():
            m.up_weight.fill_(1e20)
            m.gate_weight.fill_(1e20)
        with self.assertRaisesRegex(ValueError,"SwiGLU gated product"):
            m(torch.ones(1,1,1))

    def test_down_projection_overflow(self):
        m = SwiGLUFeedForward(1,1,bias=False)
        with torch.no_grad():
            m.up_weight.fill_(2.)
            m.gate_weight.fill_(2.)
            m.down_weight.fill_(torch.finfo(torch.float32).max)
        with self.assertRaisesRegex(ValueError,"FFN down projection"):
            m(torch.ones(1,1,1))

    def test_low_dtype_cast_overflow(self):
        m = SwiGLUFeedForward(1,1,bias=False,dtype=torch.float16)
        with torch.no_grad():
            m.up_weight.fill_(100.)
            m.gate_weight.fill_(100.)
            m.down_weight.fill_(100.)
        with self.assertRaisesRegex(ValueError,"returned SwiGLU"):
            m(torch.ones(1,1,1,dtype=torch.float16))


class DecoderTests(unittest.TestCase):
    def config(self):
        return ClassicalConfig(vocab_size=32,max_context=8,embedding_dim=8,num_heads=2,
                               hidden_dim=16,num_layers=2,pad_id=0)

    def test_default_parameter_count_and_types(self):
        from arabic_llm.gqa_attention import GQACausalAttention
        from arabic_llm.rmsnorm import RMSNorm
        from arabic_llm.rope import RotaryEmbedding
        cfg = ClassicalConfig()
        m = SwiGLUDecoderLM(cfg)
        self.assertEqual(m.swiglu_hidden_dim,170)
        self.assertEqual(sum(p.numel() for p in m.parameters()),189288)
        self.assertEqual(m.expected_parameter_count,189288)
        for block in m.blocks:
            self.assertIsInstance(block.ffn,SwiGLUFeedForward)
            self.assertIsInstance(block.norm1,RMSNorm)
            self.assertIsInstance(block.norm2,RMSNorm)
            self.assertIsInstance(block.attention,GQACausalAttention)
        self.assertIsInstance(m.final_norm,RMSNorm)
        self.assertFalse(hasattr(m,"position_weight"))

    def test_explicit_width_parameter_count(self):
        c = self.config()
        baseline = GQADecoderLM(c,num_kv_heads=1)
        for h in (3,10,17):
            m = SwiGLUDecoderLM(c,swiglu_hidden_dim=h,num_kv_heads=1)
            expected = baseline.expected_parameter_count + c.num_layers * (
                3*c.embedding_dim*h+2*h+c.embedding_dim -
                (2*c.embedding_dim*c.hidden_dim+c.hidden_dim+c.embedding_dim)
            )
            self.assertEqual(m.expected_parameter_count,expected)
            self.assertEqual(sum(p.numel() for p in m.parameters()),expected)

    def test_all_kv_variants(self):
        c = ClassicalConfig()
        for kv,count in ((4,197480),(2,189288),(1,185192)):
            m = SwiGLUDecoderLM(c,num_kv_heads=kv)
            self.assertEqual(m.expected_parameter_count,count)
            self.assertEqual(sum(p.numel() for p in m.parameters()),count)

    def test_default_paired_invariants(self):
        for dtype in (torch.float32,torch.float64):
            c = ClassicalConfig()
            for seed in (2026,2027,2028):
                a = GQADecoderLM(c,dtype=dtype,seed=seed)
                b = SwiGLUDecoderLM(c,dtype=dtype,seed=seed)
                old = dict(a.named_parameters())
                new = dict(b.named_parameters())
                shared = {n for n in old if ".ffn." not in n}
                self.assertEqual(shared,{n for n in new if ".ffn." not in n})
                for n in shared:
                    self.assertTrue(torch.equal(old[n],new[n]),n)
                    self.assertNotEqual(old[n].data_ptr(),new[n].data_ptr())
                for i in range(c.num_layers):
                    self.assertTrue(torch.equal(a.blocks[i].ffn.up_weight[:170],b.blocks[i].ffn.up_weight))
                    self.assertTrue(torch.equal(a.blocks[i].ffn.down_bias,b.blocks[i].ffn.down_bias))
                    self.assertTrue(torch.equal(a.blocks[i].ffn.up_bias[:170],b.blocks[i].ffn.up_bias))

    def test_rng_and_blocks_independent(self):
        state = torch.random.get_rng_state()
        m = SwiGLUDecoderLM(self.config(),seed=42)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertFalse(torch.equal(m.blocks[0].ffn.up_weight,m.blocks[1].ffn.up_weight))
        self.assertNotEqual(m.blocks[0].ffn.up_weight.data_ptr(),m.blocks[1].ffn.up_weight.data_ptr())

    def test_padding_and_causality(self):
        m = SwiGLUDecoderLM(self.config(),dtype=torch.float64,num_kv_heads=1)
        ids = torch.tensor([[1,2,0,3,4,5]])
        altered = ids.clone()
        altered[0,4:] = torch.tensor([6,7])
        out1,out2 = m(ids),m(altered)
        torch.testing.assert_close(out1[:,:4],out2[:,:4],rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(out1[:,:4],m(ids[:,:4]),rtol=1e-12,atol=1e-12)
        self.assertEqual(torch.count_nonzero(out1[:,2]).item(),0)
        self.assertEqual(torch.count_nonzero(m(torch.zeros_like(ids))).item(),0)
        self.assertEqual(out1.shape,(1,6,32))

    def test_mask_and_bad_ids(self):
        m = SwiGLUDecoderLM(self.config())
        ids = torch.tensor([[1,0,3]])
        torch.testing.assert_close(m(ids),m(ids,valid_mask=ids!=0),atol=0,rtol=0)
        with self.assertRaises(ValueError):
            m(ids,valid_mask=torch.ones_like(ids,dtype=torch.bool))
        with self.assertRaises(TypeError):
            m(ids.float())
        with self.assertRaises(ValueError):
            m(torch.ones(1,9,dtype=torch.int64))

    def test_forward_and_train_step(self):
        m = SwiGLUDecoderLM(self.config())
        ids = torch.tensor([[1,2,3,4],[2,3,4,5]],dtype=torch.long)
        target = torch.tensor([[2,3,4,5],[3,4,5,6]],dtype=torch.long)
        opt = torch.optim.AdamW(m.parameters(),lr=1e-3)
        before = m.blocks[0].ffn.gate_weight.detach().clone()
        out = m(ids)
        F.cross_entropy(out.reshape(-1,32),target.reshape(-1)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        opt.step()
        self.assertFalse(torch.equal(before,m.blocks[0].ffn.gate_weight))
        self.assertTrue(torch.isfinite(m(ids)).all())

    def test_strict_prior_state_incompatible(self):
        c = self.config()
        a,b = GQADecoderLM(c),SwiGLUDecoderLM(c)
        with self.assertRaises(RuntimeError):
            b.load_state_dict(a.state_dict(),strict=True)

    def test_strict_current_state_roundtrip(self):
        c = self.config()
        a,b = [SwiGLUDecoderLM(c,seed=s) for s in (1,2)]
        b.load_state_dict(a.state_dict(),strict=True)
        ids = torch.tensor([[1,2,0,3]])
        self.assertTrue(torch.equal(a(ids),b(ids)))

    def test_invalid_config_or_width(self):
        with self.assertRaises(TypeError):
            SwiGLUDecoderLM(None)
        for h in (True,0,-1,1.5):
            with self.assertRaises(ValueError):
                SwiGLUDecoderLM(self.config(),swiglu_hidden_dim=h)


if __name__ == "__main__":
    unittest.main()
