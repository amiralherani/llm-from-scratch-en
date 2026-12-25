"""CH20: a real matrix check of precision on CPU, and an oracle for loss scaling."""
from dataclasses import FrozenInstanceError
import unittest

import torch

from arabic_llm.precision import PrecisionPolicy, LossScaler, DynamicLossScaler


def param_with_grad(values, dtype=torch.float32):
    g = torch.tensor(values,dtype=dtype)
    p = torch.nn.Parameter(torch.zeros_like(g))
    p.grad = g
    return p


class PrecisionPolicyTests(unittest.TestCase):
    def test_full_precision_modes(self):
        for mode,dtype in (('fp32',torch.float32),('fp64',torch.float64)):
            policy=PrecisionPolicy(mode)
            p=torch.nn.Parameter(torch.eye(3,dtype=dtype))
            self.assertEqual(policy.parameter_dtype,dtype)
            self.assertIsNone(policy.autocast_dtype)
            self.assertFalse(policy.requires_scaling)
            self.assertEqual(policy.validate_parameters([p]),torch.device('cpu'))
            with policy.autocast('cpu'):
                self.assertFalse(torch.is_autocast_enabled('cpu'))
                self.assertEqual((p@p).dtype,dtype)

    def test_cpu_bf16_matmul_keeps_master_weights_and_grad_fp32(self):
        policy=PrecisionPolicy("bf16")
        p=torch.nn.Parameter(torch.tensor([[1.,2.],[3.,4.]]))
        x=torch.tensor([[.5,.25],[-.5,.25]])
        self.assertEqual(policy.validate_parameters([p]),torch.device('cpu'))
        self.assertEqual(policy.parameter_dtype,torch.float32)
        self.assertEqual(policy.autocast_dtype,torch.bfloat16)
        self.assertFalse(policy.requires_scaling)
        with policy.autocast('cpu'):
            self.assertTrue(torch.is_autocast_enabled('cpu'))
            output=p@x
            self.assertEqual(output.dtype,torch.bfloat16)
            loss=output.float().sum()
        self.assertFalse(torch.is_autocast_enabled('cpu'))
        loss.backward()
        self.assertEqual(p.dtype,torch.float32)
        self.assertEqual(p.grad.dtype,torch.float32)
        torch.testing.assert_close(p.grad,torch.tensor([[.75,-.25],[.75,-.25]]))

    def test_cpu_fp16_rejected(self):
        policy=PrecisionPolicy('fp16')
        self.assertEqual(policy.parameter_dtype,torch.float32)
        self.assertEqual(policy.autocast_dtype,torch.float16)
        self.assertTrue(policy.requires_scaling)
        with self.assertRaises(ValueError):
            policy.validate_device('cpu')

    def test_full_precision_nested_restores_autocast(self):
        with PrecisionPolicy('bf16').autocast('cpu'):
            self.assertTrue(torch.is_autocast_enabled('cpu'))
            with PrecisionPolicy('fp32').autocast('cpu'):
                self.assertFalse(torch.is_autocast_enabled('cpu'))
            self.assertTrue(torch.is_autocast_enabled('cpu'))
        self.assertFalse(torch.is_autocast_enabled('cpu'))

    def test_master_dtype_validation(self):
        for mode,dtype in (('bf16',torch.bfloat16),('bf16',torch.float64),
                           ('fp32',torch.float64),('fp64',torch.float32)):
            p=torch.nn.Parameter(torch.zeros(1,dtype=dtype))
            with self.subTest(mode=mode,dtype=dtype):
                with self.assertRaises((ValueError,TypeError)):
                    PrecisionPolicy(mode).validate_parameters([p])

    def test_invalid_modes_and_devices(self):
        for mode in ('amp','FP32','',None,False):
            with self.assertRaises(ValueError):PrecisionPolicy(mode)
        for device in ('meta','mps','cpu:1'):
            with self.assertRaises(ValueError):PrecisionPolicy().validate_device(device)
        if not torch.cuda.is_available():
            with self.assertRaises(ValueError):PrecisionPolicy('fp16').validate_device('cuda')
        else:
            with self.assertRaises(ValueError):PrecisionPolicy('fp16').validate_device(f'cuda:{torch.cuda.device_count()}')

    def test_policy_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            PrecisionPolicy().mode='fp64'

    def test_duplicate_param_rejected(self):
        p=torch.nn.Parameter(torch.ones(2))
        with self.assertRaises(ValueError):PrecisionPolicy().validate_parameters([p,p])


class LossScalerTests(unittest.TestCase):
    def test_scalar_autograd_oracle_across_microbatches(self):
        p=torch.nn.Parameter(torch.tensor([2.]))
        scaler=LossScaler(init_scale=8.)
        self.assertIs(DynamicLossScaler,LossScaler)
        # the mean loss of a window: (p²+3p)/2, and the derivative at p=2 is 3.5.
        scaler.scale_loss(p.square().sum()/2).backward()
        scaler.scale_loss((3*p).sum()/2).backward()
        self.assertEqual(p.grad.item(),28.)
        self.assertTrue(scaler.unscale_([p]))
        self.assertEqual(p.grad.item(),3.5)
        self.assertEqual(scaler.scale,8.)
        self.assertEqual(scaler.growth_tracker,0)
        scaler.update(False)
        self.assertEqual(scaler.growth_tracker,1)

    def test_growth_backoff_and_bounds(self):
        s=LossScaler(init_scale=4.,growth_interval=2,max_scale=10.,min_scale=2.)
        for found_inf,scale,tracker in (
          (False,4.,1),(False,8.,0),(False,8.,1),(False,10.,0),
          (False,10.,1),(False,10.,0),(True,5.,0),(False,5.,1),
          (True,2.5,0),(True,2.,0),(True,2.,0)):
            s.update(found_inf)
            self.assertEqual(s.scale,scale)
            self.assertEqual(s.growth_tracker,tracker)

    def test_overflow_late_gradient_leaves_all_unchanged(self):
        for nonfinite in (float('inf'),float('nan')):
            p,q=param_with_grad([32.]),param_with_grad([nonfinite])
            s=LossScaler(init_scale=8.,growth_interval=2)
            self.assertFalse(s.unscale_([p,q]))
            self.assertEqual(p.grad.item(),32.)
            self.assertFalse(torch.isfinite(q.grad).item())
            self.assertEqual(s.scale,8.)
            s.update(True)
            self.assertEqual(s.scale,4.)
            self.assertEqual(s.growth_tracker,0)

    def test_recovery_after_overflow(self):
        p=param_with_grad([float('inf')]);s=LossScaler(init_scale=8.)
        self.assertFalse(s.unscale_([p]));s.update(True)
        p.grad=torch.tensor([12.])
        self.assertTrue(s.unscale_([p]));s.update(False)
        self.assertEqual(p.grad.item(),3.)
        self.assertEqual(s.scale,4.)

    def test_fp64_grad_and_scale_one(self):
        p=param_with_grad([5e300],torch.float64)
        self.assertTrue(LossScaler(init_scale=2.).unscale_([p]))
        self.assertEqual(p.grad.item(),2.5e300)
        identity=p.grad
        self.assertTrue(LossScaler(init_scale=1.).unscale_([p]))
        self.assertIs(p.grad,identity)

    def test_scaled_loss_overflow_is_visible(self):
        s=LossScaler(init_scale=8.)
        x=torch.tensor(1e38,dtype=torch.float32,requires_grad=True)
        self.assertTrue(torch.isinf(s.scale_loss(x)).item())

    def test_nonfinite_unscaled_loss_rejected(self):
        s=LossScaler()
        for bad in (float('nan'),float('inf')):
            with self.assertRaises(FloatingPointError):
                s.scale_loss(torch.tensor(bad))

    def test_bad_loss_type_shape(self):
        s=LossScaler()
        for loss in (1.,torch.tensor([1.]),torch.tensor(1),torch.tensor(1.,dtype=torch.float16),
                     torch.tensor(1.,device='meta')):
            with self.assertRaises(ValueError):s.scale_loss(loss)

    def test_unscale_structural_error_not_overflow(self):
        p,q=param_with_grad([32.]),param_with_grad([2.]);q.grad=None
        s=LossScaler(init_scale=8.)
        with self.assertRaises(RuntimeError):s.unscale_([p,q])
        self.assertEqual(p.grad.item(),32.)
        self.assertTrue(s.unscale_([p,q],require_all=False))
        self.assertEqual(p.grad.item(),4.)

    def test_hyperparameters_invalid(self):
        cases=({'init_scale':.5},{'init_scale':float('inf')},{'init_scale':True},
               {'min_scale':.1},{'min_scale':65537.},{'max_scale':100.},
               {'max_scale':1e40},{'growth_interval':True},{'growth_interval':0},
               {'growth_factor':1.},{'growth_factor':float('nan')},
               {'backoff_factor':1.},{'backoff_factor':0.},{'min_scale':10**1000})
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):LossScaler(**kwargs)

    def test_update_strict_bool(self):
        s=LossScaler()
        with self.assertRaises(ValueError):s.update(1)
        self.assertEqual(s.growth_tracker,0)


if __name__ == "__main__":
    unittest.main()
