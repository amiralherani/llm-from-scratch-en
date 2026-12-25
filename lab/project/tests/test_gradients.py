"""CH20: a stable norm and atomic gradient clipping before the candidates are fixed."""
import math
import unittest

import torch

from arabic_llm.gradients import validate_gradients, global_grad_norm, clip_grad_norm_


def param(values, dtype=torch.float64):
    g = torch.tensor(values, dtype=dtype)
    p = torch.nn.Parameter(torch.zeros_like(g))
    p.grad = g
    return p


class GradientsTests(unittest.TestCase):
    def test_scalar_oracle_and_identity(self):
        p, q = param([3.]), param([-4.])
        refs = (p.grad, q.grad)
        self.assertEqual(global_grad_norm([p,q]), 5.)
        self.assertEqual(clip_grad_norm_([p,q], 2.5), 5.)
        self.assertEqual(p.grad.item(),1.5)
        self.assertEqual(q.grad.item(),-2.)
        self.assertEqual(global_grad_norm([p,q]),2.5)
        self.assertIs(p.grad,refs[0])
        self.assertIs(q.grad,refs[1])
        self.assertEqual(p.item(),0.)

    def test_zero_and_inactive_clipping(self):
        p, q = param([0.,0.]),param([-.1,.2])
        self.assertEqual(global_grad_norm([p]),0.)
        self.assertEqual(clip_grad_norm_([p],.001),0.)
        before=q.grad.clone()
        self.assertEqual(clip_grad_norm_([q],1.), math.hypot(.1,.2))
        torch.testing.assert_close(q.grad,before,atol=0,rtol=0)

    def test_fp32_large_norm_no_square_overflow(self):
        p = param([3e37,-4e37],torch.float32)
        oracle = math.hypot(*p.grad.tolist())
        self.assertAlmostEqual(global_grad_norm([p])/oracle,1.,places=14)
        self.assertEqual(clip_grad_norm_([p],1.),oracle)
        torch.testing.assert_close(p.grad,torch.tensor([.6,-.8]),atol=1e-7,rtol=1e-7)

    def test_large_fp64_norm(self):
        p,q=param([3e300]),param([4e300])
        self.assertAlmostEqual(global_grad_norm([p,q])/5e300,1.,places=14)

    def test_tiny_fp64_norm(self):
        p,q=param([3e-300]),param([4e-300])
        self.assertAlmostEqual(global_grad_norm([p,q])/5e-300,1.,places=14)

    def test_fp64_subnormal_norm(self):
        p=param([5e-324])
        self.assertEqual(global_grad_norm([p]),5e-324)

    def test_factor_underflows_but_clipped_value_does_not(self):
        p=param([1e308])
        self.assertEqual(clip_grad_norm_([p],1e-300),1e308)
        self.assertEqual(p.grad.item(),1e-300)

    def test_preserve_tiny_component_when_ratio_representable(self):
        p=param([1e300,1e-300])
        self.assertEqual(clip_grad_norm_([p],5e299),1e300)
        self.assertEqual(p.grad.tolist(),[5e299,5e-301])

    def test_true_fp64_norm_overflow_rejected_without_mutation(self):
        p,q=param([1.7e308]),param([1.7e308])
        with self.assertRaises(FloatingPointError):
            clip_grad_norm_([p,q],1.)
        self.assertEqual(p.grad.item(),1.7e308)
        self.assertEqual(q.grad.item(),1.7e308)

    def test_late_nonfinite_is_atomic(self):
        for bad in (float('nan'),float('inf'),-float('inf')):
            p,q=param([3.,4.]),param([bad])
            before=p.grad.clone()
            with self.assertRaises(FloatingPointError):
                clip_grad_norm_([p,q],1.)
            torch.testing.assert_close(p.grad,before,atol=0,rtol=0)
            self.assertFalse(torch.isfinite(q.grad).all().item())

    def test_missing_gradient_policy(self):
        p,q=param([3.]),param([4.]);q.grad=None
        with self.assertRaises(RuntimeError):
            global_grad_norm([p,q])
        self.assertEqual(global_grad_norm([p,q],require_all=False),3.)
        with self.assertRaises(ValueError):
            global_grad_norm([q],require_all=False)

    def test_duplicate_parameter(self):
        p=param([1.])
        with self.assertRaises(ValueError):
            validate_gradients([p,p])

    def test_shared_parameter_storage(self):
        p=param([1.]);q=torch.nn.Parameter(p.detach());q.grad=torch.ones_like(q)
        with self.assertRaises(ValueError):
            validate_gradients([p,q])

    def test_shared_gradient_storage(self):
        p,q=param([1.]),param([2.]);q.grad=p.grad
        with self.assertRaises(ValueError):
            validate_gradients([p,q])

    def test_gradient_aliases_parameter_storage(self):
        p,q=param([1.]),param([2.]);q.grad=p.detach()
        with self.assertRaises(ValueError):
            clip_grad_norm_([p,q],.5)

    def test_sparse_gradient_unsupported(self):
        p=param([0.,0.,0.])
        p.grad=torch.sparse_coo_tensor([[0,2]],[1.,2.],size=(3,),dtype=p.dtype)
        with self.assertRaises(ValueError):
            validate_gradients([p])

    def test_noncontiguous_grad_unsupported(self):
        p=param([[0.,0.],[0.,0.]])
        p.grad=torch.ones_like(p).T
        with self.assertRaises(ValueError):
            validate_gradients([p])

    def test_invalid_threshold(self):
        p=param([1.])
        for x in (0.,-1.,float('nan'),float('inf'),True,'1',10**1000):
            with self.subTest(x=x):
                with self.assertRaises(ValueError):clip_grad_norm_([p],x)
        self.assertEqual(p.grad.item(),1.)

    def test_flags_and_structure(self):
        p=param([float('nan')])
        self.assertIs(validate_gradients([p],check_finite=False)[0],p.grad)
        for flag in (1,None,''):
            with self.assertRaises(ValueError):validate_gradients([p],check_finite=flag)
        with self.assertRaises(ValueError):
            validate_gradients([])
        with self.assertRaises(TypeError):
            validate_gradients([param([1.],torch.float16)])


if __name__ == '__main__':
    unittest.main()
