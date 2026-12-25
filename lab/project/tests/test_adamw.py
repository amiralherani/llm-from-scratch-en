"""CH19: tests of the equations, the equivalence, and rejection before the candidates are fixed."""
from __future__ import annotations

from copy import deepcopy
import math
import unittest

import torch

from arabic_llm.adamw import ReferenceAdamW


def parameter(values=(1., -2.), dtype=torch.float64):
    return torch.nn.Parameter(torch.tensor(values, dtype=dtype))


def set_gradient(p, values):
    p.grad = torch.tensor(values, device=p.device, dtype=p.dtype).reshape(p.shape)


def snapshots(optimizer):
    params = [p for group in optimizer.param_groups for p in group['params']]
    return [p.detach().clone() for p in params], deepcopy(optimizer.state_dict())


class AdamWTests(unittest.TestCase):
    def assert_snapshot_equal(self, old, optimizer):
        weights, state = old
        after_weights, after_state = snapshots(optimizer)
        for p, q in zip(weights, after_weights):
            torch.testing.assert_close(p, q, atol=0, rtol=0, equal_nan=True)
        self.assertEqual(state['param_groups'], after_state['param_groups'])
        self.assertEqual(state['state'].keys(), after_state['state'].keys())
        for k, old_entry in state['state'].items():
            new_entry = after_state['state'][k]
            self.assertEqual(old_entry.keys(), new_entry.keys())
            for field, value in old_entry.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, new_entry[field], atol=0, rtol=0, equal_nan=True)
                else:
                    self.assertEqual(value, new_entry[field])

    def test_default_state_lazy(self):
        p = parameter()
        o = ReferenceAdamW([p])
        self.assertEqual(len(o.state), 0)
        self.assertEqual(o.param_groups[0]['lr'], .001)
        self.assertEqual(o.param_groups[0]['weight_decay'], .01)

    def test_first_scalar_step_against_manual_formula(self):
        p = parameter((2.,))
        o = ReferenceAdamW([p], lr=.125, betas=(.5,.75), eps=.1, weight_decay=.2)
        set_gradient(p, (.4,))
        o.step()
        # m̂=g, v̂=g², eps outside sqrt; shrink old weight separately.
        expected = 2. * (1-.125*.2) - .125*.4/(.4+.1)
        self.assertAlmostEqual(p.item(), expected, places=14)
        self.assertAlmostEqual(o.state[p]['exp_avg'].item(), .2, places=14)
        self.assertAlmostEqual(o.state[p]['exp_avg_sq'].item(), .04, places=14)
        self.assertEqual(o.state[p]['step'], 1)

    def test_scalar_multiple_steps_independent_python(self):
        p = parameter((-.75,))
        o = ReferenceAdamW([p], lr=.02, betas=(.8,.91), eps=.01, weight_decay=.17)
        x, m, v = -.75, 0., 0.
        for k, g in enumerate([.7,-.1,0.,-.44,.003],1):
            lr = .02/k
            o.param_groups[0]['lr'] = lr
            set_gradient(p,(g,));o.step()
            m=.8*m+.2*g
            v=.91*v+.09*g*g
            x=x*(1-lr*.17)-lr*(m/(1-.8**k))/(math.sqrt(v/(1-.91**k))+.01)
            self.assertAlmostEqual(x, p.item(), places=14)
            self.assertAlmostEqual(m,o.state[p]['exp_avg'].item(), places=14)
            self.assertAlmostEqual(v,o.state[p]['exp_avg_sq'].item(), places=14)

    def _parity(self, dtype):
        original=[parameter((.41,-.28,1.3),dtype),parameter((2.1,-.11),dtype)]
        reference=[torch.nn.Parameter(p.detach().clone()) for p in original]
        cfg=dict(lr=.003, betas=(.84,.985), eps=2e-7, weight_decay=.11)
        opt=ReferenceAdamW([{'params':[original[0]]},{'params':[original[1]],'weight_decay':0.}],**cfg)
        ref=torch.optim.AdamW([{'params':[reference[0]]},{'params':[reference[1]],'weight_decay':0.}],**cfg,foreach=False,fused=False)
        trace=[((.4,-.1,.3),(.03,.8)),((0.,0.,0.),None),(None,(-.2,0.)),((.11,.02,-.03),(0.,0.)),((-.14,.1,.8),(-.01,.3))]
        for step, grads in enumerate(trace,1):
            for p,q,g in zip(original,reference,grads):
                p.grad=q.grad=None
                if g is not None:
                    set_gradient(p,g);set_gradient(q,g)
            for group,rgroup in zip(opt.param_groups,ref.param_groups):
                group['lr']=rgroup['lr']=cfg['lr']/(step**.5)
            opt.step();ref.step()
            tol=1e-13 if dtype==torch.float64 else 1e-6
            for p,q in zip(original,reference):
                torch.testing.assert_close(p,q,atol=tol,rtol=tol)
                self.assertEqual(opt.state[p]['step'],int(ref.state[q]['step'].item()))
                for key in ('exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(opt.state[p][key],ref.state[q][key],atol=tol,rtol=tol)

    def test_pytorch_parity_fp64(self): self._parity(torch.float64)
    def test_pytorch_parity_fp32(self): self._parity(torch.float32)

    def test_none_gradient_no_state_no_decay(self):
        p=parameter(); o=ReferenceAdamW([p],weight_decay=.5); before=snapshots(o);o.step()
        self.assert_snapshot_equal(before,o)

    def test_none_gradient_preserves_old_state(self):
        p=parameter();o=ReferenceAdamW([p]);set_gradient(p,(.1,.2));o.step();p.grad=None
        before=snapshots(o);o.step();self.assert_snapshot_equal(before,o)

    def test_explicit_zero_gradient_applies_decay(self):
        p=parameter();o=ReferenceAdamW([p],lr=.1,weight_decay=.5);orig=p.detach().clone()
        p.grad=torch.zeros_like(p);o.step()
        torch.testing.assert_close(p,orig*.95,rtol=0,atol=0)
        self.assertEqual(o.state[p]['step'],1)
        self.assertEqual(o.state[p]['exp_avg'].count_nonzero().item(),0)

    def test_zero_lr_still_updates_moments(self):
        p=parameter();o=ReferenceAdamW([p],lr=0.); orig=p.detach().clone();set_gradient(p,(.1,-.2));o.step()
        torch.testing.assert_close(p,orig,rtol=0,atol=0)
        self.assertEqual(o.state[p]['step'],1);self.assertGreater(o.state[p]['exp_avg'].norm().item(),0.)

    def test_zero_betas(self):
        p=parameter((1.,));o=ReferenceAdamW([p],lr=.2,betas=(0.,0.),eps=.1,weight_decay=0.);set_gradient(p,(.4,));o.step()
        self.assertAlmostEqual(p.item(),1-.2*.4/.5,places=14)

    def test_tied_duplicate_rejected(self):
        p=parameter()
        with self.assertRaises(ValueError): ReferenceAdamW([p,p])

    def test_tied_storage_alias_rejected(self):
        p=parameter();q=torch.nn.Parameter(p.detach())
        with self.assertRaises(ValueError): ReferenceAdamW([p,q])

    def test_duplicate_in_other_groups(self):
        p=parameter()
        with self.assertRaises(ValueError): ReferenceAdamW([{'params':[p]},{'params':[p]}])

    def test_add_group_reject_is_nonmutating(self):
        p=parameter();o=ReferenceAdamW([p]);before=snapshots(o)
        with self.assertRaises(ValueError):o.add_param_group({'params':[p]})
        self.assert_snapshot_equal(before,o)

    def test_empty_parameter_group(self):
        with self.assertRaises(ValueError):ReferenceAdamW([{'params':[]}])

    def test_half_unsupported(self):
        with self.assertRaises(TypeError):ReferenceAdamW([parameter(dtype=torch.float16)])

    def test_nonleaf_unsupported(self):
        p=parameter()
        with self.assertRaises(ValueError):ReferenceAdamW([p+p])

    def test_noncontiguous_parameter_unsupported(self):
        p=torch.nn.Parameter(torch.ones(2,3).T)
        self.assertFalse(p.is_contiguous())
        with self.assertRaises(ValueError):ReferenceAdamW([p])

    def test_empty_parameter_unsupported(self):
        with self.assertRaises(ValueError):ReferenceAdamW([parameter(())])

    def test_meta_parameter_unsupported(self):
        with self.assertRaises(ValueError):ReferenceAdamW([torch.nn.Parameter(torch.zeros(1,device='meta'))])

    def test_invalid_lr(self):
        for x in (-1.,True,float('inf'),float('nan'),'0.1'):
            with self.subTest(x=x),self.assertRaises(ValueError):ReferenceAdamW([parameter()],lr=x)

    def test_invalid_betas(self):
        for pair in ((1.,.9),(-.1,.9),(True,.9),(.1,float('nan')), (.1,),None):
            with self.subTest(pair=pair),self.assertRaises(ValueError):ReferenceAdamW([parameter()],betas=pair)

    def test_invalid_eps(self):
        for e in (0.,-.1,False,float('inf'),float('nan')):
            with self.subTest(e=e),self.assertRaises(ValueError):ReferenceAdamW([parameter()],eps=e)

    def test_invalid_decay(self):
        for wd in (-.1,True,float('nan'),float('inf')):
            with self.subTest(wd=wd),self.assertRaises(ValueError):ReferenceAdamW([parameter()],weight_decay=wd)

    def test_group_unsupported_option(self):
        with self.assertRaises(ValueError):ReferenceAdamW([{'params':[parameter()],'amsgrad':True}])

    def test_sparse_gradient_rejected(self):
        p=parameter();o=ReferenceAdamW([p]);p.grad=torch.sparse_coo_tensor([[1]],[2.],(2,),dtype=p.dtype)
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_nan_on_later_parameter_is_atomic(self):
        p,q=parameter(),parameter();o=ReferenceAdamW([p,q]);set_gradient(p,(.1,.2));set_gradient(q,(float('nan'),.7))
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_bad_gradient_after_first_step_is_atomic(self):
        p,q=parameter(),parameter();o=ReferenceAdamW([p,q]);set_gradient(p,(.3,.2));set_gradient(q,(.7,.5));o.step()
        set_gradient(q,(float('inf'),.7));before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_moment_overflow_on_later_parameter_is_atomic(self):
        p,q=parameter(dtype=torch.float32),parameter(dtype=torch.float32)
        o=ReferenceAdamW([p,q]);set_gradient(p,(.1,.2));set_gradient(q,(1e30,1e30))
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_invalid_second_moment_is_atomic(self):
        p,q=parameter(),parameter();o=ReferenceAdamW([p,q])
        set_gradient(p,(.3,.2));set_gradient(q,(.7,.5));o.step()
        o.state[q]['exp_avg_sq'][0] = -1
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_invalid_state_step_is_atomic(self):
        p=parameter();o=ReferenceAdamW([p]);set_gradient(p,(.2,.3));o.step()
        o.state[p]['step'] = 0
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_invalid_state_shape_is_atomic(self):
        p=parameter();o=ReferenceAdamW([p]);set_gradient(p,(.2,.3));o.step()
        o.state[p]['exp_avg'] = torch.zeros(3,dtype=p.dtype)
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_nonfinite_parameter_is_atomic(self):
        p,q=parameter(),parameter((float('inf'),-2.))
        o=ReferenceAdamW([p,q]);set_gradient(p,(.1,.2))
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_mutated_group_lr_fails_atomically(self):
        p,q=parameter(),parameter();o=ReferenceAdamW([{'params':[p]},{'params':[q]}])
        set_gradient(p,(.3,.2));set_gradient(q,(.7,.5));o.param_groups[1]['lr']=-1
        before=snapshots(o)
        with self.assertRaises(ValueError):o.step()
        self.assert_snapshot_equal(before,o)

    def test_invalid_inactive_state_is_not_silently_ignored(self):
        p,q=parameter(),parameter();o=ReferenceAdamW([p,q])
        set_gradient(p,(.3,.2));o.state[q]=[]
        weights=p.detach().clone()
        with self.assertRaises(ValueError):o.step()
        torch.testing.assert_close(weights,p,atol=0,rtol=0)
        self.assertEqual(o.state[q],[])
        self.assertNotIn(p,o.state)

    def test_closure_runs_with_grad_enabled(self):
        p=parameter();o=ReferenceAdamW([p])
        def closure():
            o.zero_grad(set_to_none=True)
            loss=(p**2).sum()
            loss.backward()
            return loss
        with torch.no_grad():
            returned=o.step(closure)
        self.assertEqual(returned.item(),5.)
        self.assertEqual(o.state[p]['step'],1)
        torch.testing.assert_close(p.grad,torch.tensor((2.,-4.),dtype=p.dtype),atol=0,rtol=0)

    def test_state_dict_round_trip_and_next_step(self):
        p,q=parameter(),parameter((-.2,.9));o=ReferenceAdamW([p,q],lr=.02)
        set_gradient(p,(.5,.3));set_gradient(q,(-.5,.1));o.step()
        p2,q2=torch.nn.Parameter(p.detach().clone()),torch.nn.Parameter(q.detach().clone())
        resumed=ReferenceAdamW([p2,q2],lr=.8)
        resumed.load_state_dict(deepcopy(o.state_dict()))
        self.assert_snapshot_equal(snapshots(o),resumed)
        self.assertEqual(resumed.param_groups[0]['lr'],.02)
        for k in range(3):
            values = (.2+k,-.34)
            set_gradient(p,values);set_gradient(p2,values)
            set_gradient(q,(-.1,.4));set_gradient(q2,(-.1,.4))
            o.step();resumed.step()
        self.assert_snapshot_equal(snapshots(o),resumed)

    def test_gradients_not_mutated(self):
        p=parameter();o=ReferenceAdamW([p]);set_gradient(p,(.5,.3))
        before=p.grad.clone()
        o.step()
        torch.testing.assert_close(before,p.grad,atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
