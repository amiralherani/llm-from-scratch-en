"""CH18: tests of causal isolation, local positions, and training equivalence."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase, mock

import torch
from torch.nn import functional as F

from arabic_llm.classical_training import masked_next_token_nll
from arabic_llm.efficient_decoder import EfficientDecoderLM
from arabic_llm.model_config import load_model_config
from arabic_llm.modern_decoder import ModernDecoderLM
from arabic_llm.packed_data import Segment, PackedRow, collate_packed_rows
from arabic_llm.packed_decoder import (
    PackedDecoderLM, packed_batch_nll, packed_causal_mask, packed_grouped_sdpa,
    rotate_packed_positions,
)
from arabic_llm.rope import RotaryEmbedding
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
PAD, BOS, EOS = (ByteBPETokenizer.PAD_ID, ByteBPETokenizer.BOS_ID, ByteBPETokenizer.EOS_ID)


def _batch(vocab_size=768, max_context=128):
    # the second segment of A continues from the same content token, not a synthetic BOS.
    a0 = Segment("a", 0, 5, (BOS, 11, 12), (11, 12, 13), "train")
    a1 = Segment("a", 3, 5, (13, 14), (14, EOS), "train")
    b = Segment("b", 0, 2, (BOS, 21), (21, EOS), "train")
    c = Segment("c", 0, 1, (BOS,), (EOS,), "train")
    rows = (PackedRow((a0, b)), PackedRow((a1, c)))
    return collate_packed_rows(rows, vocab_size=vocab_size, max_context=max_context, split="train")


def _independent_segments(model, batch):
    """An independent reference: calling CH16 for each segment, without the CH18 mask or the new RoPE."""
    rows = []
    losses = []
    count = 0
    for row in batch.rows:
        out = []
        for seg in row.segments:
            x = torch.tensor([seg.input_ids])
            labels = torch.tensor([seg.labels])
            logits = model(x)
            nll, n = masked_next_token_nll(logits, labels)
            losses.append(nll)
            count += n
            out.append(logits)
        pad = batch.input_ids.shape[1] - row.length
        out.append(torch.zeros((1,pad,model.config.vocab_size), dtype=model.token_embedding.weight.dtype))
        rows.append(torch.cat(out, dim=1))
    return torch.cat(rows), torch.stack(losses).sum(), count


class MaskAndPositionTests(TestCase):
    def test_logical_mask_exact(self):
        segments = torch.tensor([[0,0,1,1,-1],[0,1,1,-1,-1]])
        mask = packed_causal_mask(segments)
        expected = torch.tensor([
            [[1,0,0,0,0],[1,1,0,0,0],[0,0,1,0,0],[0,0,1,1,0],[0,0,0,0,0]],
            [[1,0,0,0,0],[0,1,0,0,0],[0,1,1,0,0],[0,0,0,0,0],[0,0,0,0,0]]
        ], dtype=torch.bool).unsqueeze(1)
        self.assertEqual(mask.shape, (2,1,5,5))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertTrue(torch.equal(mask, expected))

    def test_all_pad_mask(self):
        self.assertFalse(packed_causal_mask(torch.full((2,3),-1)).any().item())

    def test_one_token(self):
        self.assertTrue(packed_causal_mask(torch.zeros((1,1),dtype=torch.long)).item())

    def test_segments_invalid_negative(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[0,-2]]))

    def test_segments_nonzero_start(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[1,1]]))

    def test_segments_gap(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[0,2]]))

    def test_segments_reappear(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[0,1,0]]))

    def test_segments_noncontiguous_pad(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[0,-1,1]]))

    def test_segments_invalid_mask(self):
        with self.assertRaises(ValueError):
            packed_causal_mask(torch.tensor([[0,-1]]),torch.tensor([[True,True]]))

    def test_segments_wrong_dtype(self):
        with self.assertRaises(TypeError):
            packed_causal_mask(torch.tensor([[0.,1.]]))

    def test_rotary_matches_independent_slices(self):
        rope = RotaryEmbedding(4, max_context=16)
        x = torch.randn(2,3,5,4,dtype=torch.float64,generator=torch.Generator().manual_seed(17))
        p = torch.tensor([[0,1,0,1,2],[0,0,1,2,3]])
        actual = rotate_packed_positions(rope,x,p)
        self.assertTrue(torch.equal(actual[:1,:,:2],rope(x[:1,:,:2])))
        self.assertTrue(torch.equal(actual[:1,:,2:],rope(x[:1,:,2:])))
        self.assertTrue(torch.equal(actual[1:,:,1:],rope(x[1:,:,1:])))
        self.assertTrue(torch.equal(actual[1:,:,:1],rope(x[1:,:,:1])))

    def test_rotary_padding_identity_and_gradient(self):
        rope = RotaryEmbedding(4, max_context=8)
        x = torch.randn(1,2,4,4,dtype=torch.float64,requires_grad=True)
        y = rotate_packed_positions(rope,x,torch.tensor([[0,1,-1,-1]]))
        self.assertTrue(torch.equal(y[:,:,2:],x[:,:,2:]))
        y.square().sum().backward()
        torch.testing.assert_close(x.grad,2*x,atol=1e-12,rtol=1e-12)

    def test_rotary_low_precision(self):
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(1,2,4,4,dtype=dtype)
                rope = RotaryEmbedding(4, max_context=8)
                y = rotate_packed_positions(rope,x,torch.tensor([[0,1,0,1]]))
                self.assertEqual(y.dtype,dtype)
                self.assertTrue(torch.equal(y[:,:,2:],rope(x[:,:,2:])))

    def test_rotary_bad_position(self):
        x = torch.ones(1,2,3,4)
        rope = RotaryEmbedding(4,max_context=8)
        for p in (torch.tensor([[0,1,8]]),torch.tensor([[0,-2,1]])):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    rotate_packed_positions(rope,x,p)


class PackedSDPATests(TestCase):
    def _qkv(self,dtype=torch.float64):
        g = torch.Generator().manual_seed(234)
        return tuple(torch.randn(2,h,5,d,dtype=dtype,generator=g).requires_grad_()
                     for h,d in ((4,4),(2,4),(2,3)))

    def test_against_explicit_per_query_oracle(self):
        q,k,v = self._qkv()
        seg = torch.tensor([[0,0,1,1,-1],[0,1,1,1,1]])
        rows = []
        # it does not call SDPA or the CH18 mask function; for each query we filter its keys directly.
        for b in range(2):
            heads = []
            for h in range(4):
                values = []
                for i in range(5):
                    js = [j for j in range(i+1) if seg[b,i] >= 0 and seg[b,j] == seg[b,i]]
                    if not js:
                        values.append(torch.zeros(3,dtype=q.dtype))
                        continue
                    key = k[b,h//2,js]
                    val = v[b,h//2,js]
                    w = ((key @ q[b,h,i]) / 2).softmax(dim=0)
                    values.append(w @ val)
                heads.append(torch.stack(values))
            rows.append(torch.stack(heads))
        ref = torch.stack(rows)
        ref_grad = torch.autograd.grad(ref.square().sum(), (q,k,v), retain_graph=True)
        for backend in ("sdpa_math","sdpa_auto"):
            with self.subTest(backend=backend):
                actual = packed_grouped_sdpa(q,k,v,segment_ids=seg,backend=backend)
                self.assertEqual(actual.shape,(2,4,5,3))
                torch.testing.assert_close(actual,ref,atol=2e-12,rtol=2e-12)
                for a,b in zip(torch.autograd.grad(actual.square().sum(),(q,k,v)),ref_grad):
                    torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)

    def test_all_padded_rows_zero(self):
        q,k,v = self._qkv()
        seg = torch.tensor([[0,0,1,-1,-1],[-1]*5])
        for backend in ("sdpa_math","sdpa_auto"):
            with self.subTest(backend=backend):
                y = packed_grouped_sdpa(q,k,v,segment_ids=seg,backend=backend)
                self.assertEqual(torch.count_nonzero(y[0,:,3:]).item(),0)
                self.assertEqual(torch.count_nonzero(y[1]).item(),0)
                grads = torch.autograd.grad(y.sum(),(q,k,v))
                for g in grads:
                    self.assertEqual(torch.count_nonzero(g[0,:,3:]).item(),0)
                    self.assertEqual(torch.count_nonzero(g[1]).item(),0)

    def test_cross_segment_gradient_zero(self):
        q,k,v = self._qkv()
        seg = torch.tensor([[0,0,1,1,-1],[0,1,1,1,1]])
        y = packed_grouped_sdpa(q,k,v,segment_ids=seg)
        grads = torch.autograd.grad(y[0,:,2:4].sum(),(q,k,v))
        for g in grads:
            self.assertEqual(torch.count_nonzero(g[0,:,:2]).item(),0)
            self.assertEqual(torch.count_nonzero(g[0,:,4:]).item(),0)
            self.assertEqual(torch.count_nonzero(g[1]).item(),0)

    def test_future_mask_gradient_zero(self):
        q,k,v = self._qkv()
        seg = torch.tensor([[0,0,0,0,0],[0,0,0,0,0]])
        y = packed_grouped_sdpa(q,k,v,segment_ids=seg)
        grads = torch.autograd.grad(y[0,:,0].sum(),(q,k,v))
        for g in grads:
            self.assertEqual(torch.count_nonzero(g[0,:,1:]).item(),0)

    def test_sdpa_call_safe_mask_and_options(self):
        q,k,v = self._qkv()
        seg = torch.tensor([[0,0,1,1,-1],[-1]*5])
        with mock.patch("arabic_llm.packed_decoder.F.scaled_dot_product_attention",wraps=F.scaled_dot_product_attention) as call:
            packed_grouped_sdpa(q,k,v,segment_ids=seg)
        self.assertEqual(call.call_count,1)
        args,kwargs = call.call_args
        self.assertEqual(args[1].shape,(2,4,5,4))
        self.assertEqual(args[2].shape,(2,4,5,3))
        self.assertEqual(kwargs['dropout_p'],0.0)
        self.assertIs(kwargs['is_causal'],False)
        self.assertTrue(torch.equal(kwargs['attn_mask'][1,0],torch.eye(5,dtype=torch.bool)))
        self.assertFalse(kwargs['attn_mask'][0,0,:4,4].any().item())
        self.assertTrue(kwargs['attn_mask'][0,0,4,4].item())

    def test_low_precision_output_and_grad(self):
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                q,k,v = self._qkv(dtype=dtype)
                seg = torch.tensor([[0,0,1,1,-1],[0,1,1,1,1]])
                y = packed_grouped_sdpa(q,k,v,segment_ids=seg)
                self.assertEqual(y.dtype,dtype)
                for g in torch.autograd.grad(y.float().sum(),(q,k,v)):
                    self.assertTrue(torch.isfinite(g).all())

    def test_reject_backend_non_packed(self):
        q,k,v = self._qkv()
        with self.assertRaises(ValueError):
            packed_grouped_sdpa(q,k,v,segment_ids=torch.zeros(2,5,dtype=torch.long),backend='online')


class PackedModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_model_config(ROOT/"configs/model/tiny_frozen.json",tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")

    def _model(self,**kwargs):
        return PackedDecoderLM(self.cfg,dtype=torch.float64,**kwargs)

    def test_state_dict_matches_ch16_and_ch17(self):
        packed = self._model()
        for cls in (ModernDecoderLM, EfficientDecoderLM):
            ordinary = cls(self.cfg,dtype=torch.float64)
            self.assertEqual(list(packed.state_dict()),list(ordinary.state_dict()))
            self.assertEqual(list(dict(packed.named_parameters())),list(dict(ordinary.named_parameters())))
            self.assertEqual(sum(p.numel() for p in packed.parameters()),147776)
            for name,v in ordinary.state_dict().items():
                self.assertTrue(torch.equal(packed.state_dict()[name],v))
            packed.load_state_dict(ordinary.state_dict(),strict=True)
            ordinary.load_state_dict(packed.state_dict(),strict=True)
        self.assertIs(packed.lm_head_weight,packed.token_embedding.weight)

    def test_untied_model(self):
        cfg = replace(self.cfg,tie_embeddings=False)
        ordinary = ModernDecoderLM(cfg,dtype=torch.float64)
        packed = PackedDecoderLM(cfg,dtype=torch.float64)
        self.assertIsNot(packed.lm_head_weight,packed.token_embedding.weight)
        self.assertEqual(list(ordinary.state_dict()),list(packed.state_dict()))
        for k in ordinary.state_dict():
            self.assertTrue(torch.equal(ordinary.state_dict()[k],packed.state_dict()[k]))
        batch = _batch()
        ref,_,_ = _independent_segments(ordinary,batch)
        torch.testing.assert_close(packed.forward_batch(batch),ref,atol=2e-11,rtol=2e-10)

    def test_tied_model_and_gradient_nll(self):
        batch = _batch()
        ordinary=ModernDecoderLM(self.cfg,dtype=torch.float64)
        ref,nll_ref,count_ref = _independent_segments(ordinary,batch)
        grad_ref = torch.autograd.grad(nll_ref/count_ref,tuple(ordinary.parameters()))
        for backend in ("sdpa_math","sdpa_auto"):
            with self.subTest(backend=backend):
                packed=self._model(backend=backend)
                logits = packed.forward_batch(batch)
                nll,count = packed_batch_nll(packed,batch)
                self.assertEqual(count,count_ref)
                self.assertEqual(count,int(batch.valid_mask.sum()))
                torch.testing.assert_close(logits,ref,atol=2e-11,rtol=2e-10)
                torch.testing.assert_close(nll,nll_ref,atol=2e-11,rtol=2e-10)
                for a,b in zip(torch.autograd.grad(nll/count,tuple(packed.parameters())),grad_ref):
                    torch.testing.assert_close(a,b,atol=2e-11,rtol=2e-10)

    def test_one_adamw_step_parity(self):
        batch=_batch()
        ordinary=ModernDecoderLM(self.cfg,dtype=torch.float64)
        packed=self._model()
        opt_a=torch.optim.AdamW(ordinary.parameters(),lr=3e-4,foreach=False)
        opt_b=torch.optim.AdamW(packed.parameters(),lr=3e-4,foreach=False)
        _,a,n=_independent_segments(ordinary,batch)
        b,m=packed_batch_nll(packed,batch)
        (a/n).backward(); (b/m).backward()
        opt_a.step();opt_b.step()
        for x,y in zip(ordinary.parameters(),packed.parameters()):
            torch.testing.assert_close(x,y,atol=2e-10,rtol=2e-9)

    def test_mutating_prior_segment_does_not_change_later_segment(self):
        m=self._model()
        seg=torch.tensor([[0,0,0,1,1,1]])
        pos=torch.tensor([[0,1,2,0,1,2]])
        a=torch.tensor([[BOS,1,2,3,4,5]])
        b=torch.tensor([[BOS,17,18,3,4,5]])
        x=m(a,segment_ids=seg,position_ids=pos)
        y=m(b,segment_ids=seg,position_ids=pos)
        self.assertTrue(torch.equal(x[:,3:],y[:,3:]))
        self.assertFalse(torch.equal(x[:,:3],y[:,:3]))
        grads_a=torch.autograd.grad(x[:,3:].square().mean(),tuple(m.parameters()))
        grads_b=torch.autograd.grad(y[:,3:].square().mean(),tuple(m.parameters()))
        for a,b in zip(grads_a,grads_b):
            torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

    def test_future_change_and_other_segment_not_visible(self):
        m=self._model()
        seg=torch.tensor([[0,0,0,1,1]])
        pos=torch.tensor([[0,1,2,0,1]])
        a=torch.tensor([[BOS,1,2,BOS,5]])
        b=torch.tensor([[BOS,1,27,BOS,31]])
        x=m(a,segment_ids=seg,position_ids=pos)
        y=m(b,segment_ids=seg,position_ids=pos)
        self.assertTrue(torch.equal(x[:,:2],y[:,:2]))
        self.assertFalse(torch.equal(x[:,2],y[:,2]))

    def test_different_pack_position_same_logits(self):
        m=self._model()
        # the same separate segment after a prefix of a different length, with the position reset.
        x=m(torch.tensor([[BOS,10,BOS,30,31]]),segment_ids=torch.tensor([[0,0,1,1,1]]),position_ids=torch.tensor([[0,1,0,1,2]]))
        y=m(torch.tensor([[BOS,99,98,BOS,30,31]]),segment_ids=torch.tensor([[0,0,0,1,1,1]]),position_ids=torch.tensor([[0,1,2,0,1,2]]))
        torch.testing.assert_close(x[:,-3:],y[:,-3:],atol=2e-12,rtol=2e-12)

    def test_all_pad_logits_and_parameter_gradients_zero(self):
        m=self._model()
        x=torch.full((2,3),PAD)
        seg=torch.full_like(x,-1)
        y=m(x,segment_ids=seg,position_ids=seg)
        self.assertEqual(torch.count_nonzero(y).item(),0)
        for g in torch.autograd.grad(y.sum(),tuple(m.parameters())):
            self.assertEqual(torch.count_nonzero(g).item(),0)

    def test_switch_backend_keeps_weight_objects(self):
        m=self._model()
        old=list(m.parameters())
        m.set_attention_backend('sdpa_auto')
        self.assertEqual(m.backend,'sdpa_auto')
        self.assertTrue(all(a is b for a,b in zip(old,m.parameters())))
        for layer in m.blocks:
            self.assertEqual(layer.attention.backend,'sdpa_auto')
        with self.assertRaises(ValueError):
            m.set_attention_backend('online')
        self.assertEqual(m.backend,'sdpa_auto')

    def test_valid_mask_wrong_dtype(self):
        m=self._model()
        with self.assertRaises(TypeError):
            m(torch.tensor([[1]]),segment_ids=torch.tensor([[0]]),position_ids=torch.tensor([[0]]),valid_mask=torch.ones((1,1)))

    def test_bad_position_no_reset(self):
        m=self._model()
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,2,3]]),segment_ids=torch.tensor([[0,0,1]]),position_ids=torch.tensor([[0,1,2]]))

    def test_bad_position_pad(self):
        m=self._model()
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,PAD]]),segment_ids=torch.tensor([[0,-1]]),position_ids=torch.tensor([[0,1]]))

    def test_wrong_pad_id(self):
        m=self._model()
        with self.assertRaises(ValueError):
            m(torch.tensor([[1,PAD]]),segment_ids=torch.tensor([[0,0]]),position_ids=torch.tensor([[0,1]]))

    def test_wrong_vocabulary(self):
        m=self._model()
        with self.assertRaises(ValueError):
            m.forward_batch(_batch(vocab_size=769))

    def test_wrong_context(self):
        m=self._model()
        x=torch.ones((1,m.config.context_length+1),dtype=torch.long)
        with self.assertRaises(ValueError):
            m(x,segment_ids=torch.zeros_like(x),position_ids=torch.arange(x.size(1))[None,:])

    def test_wrong_input_dtype(self):
        m=self._model()
        with self.assertRaises(TypeError):
            m(torch.tensor([[1.]]),segment_ids=torch.tensor([[0]]),position_ids=torch.tensor([[0]]))
