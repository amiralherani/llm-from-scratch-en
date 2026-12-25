"""CH28: an oracle independent of the GRPO tensor computation.

Only numeric Python operations in the oracle; then we compare with the PyTorch operations and their gradient.
No models or training/validation/test data; synthetic test tensors only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from arabic_llm.grpo import grpo_objective

ROOT = Path(__file__).resolve().parents[1]
CLIP, BETA, EPS = .2, .17, 1e-6
VALUE_TOL, GRAD_TOL, FD_TOL = 1e-12, 1e-12, 1e-8
H = 1e-5


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mean(values):
    return math.fsum(values) / len(values)


def oracle(new, old, ref, mask, rewards):
    """An independent closed numeric computation, with an analytic derivative away from the clip's change points."""
    b_count, g_count, l_count = len(new), len(new[0]), len(new[0][0])
    gradients = [[[0.] * l_count for _ in range(g_count)] for _ in range(b_count)]
    advantages = [[0.] * g_count for _ in range(b_count)]
    active = [b for b in range(b_count) if len(set(rewards[b])) > 1]
    if not active:
        return {"active_groups": 0, "policy_loss": None, "kl": None, "loss": None,
                "clip_fraction": None, "advantages": advantages, "gradients": gradients}
    policy, kl, fraction = [], [], []
    branches = {"positive_clipped": 0, "negative_clipped": 0,
                "positive_unclipped": 0, "negative_unclipped": 0}
    for b in active:
        avg = mean(rewards[b])
        sigma = math.sqrt(mean([(r - avg)**2 for r in rewards[b]]))
        for g, reward in enumerate(rewards[b]):
            a = (reward-avg)/(sigma+EPS)
            advantages[b][g] = a
            js = [j for j in range(l_count) if mask[b][g][j]]
            normalization = 1/(len(active)*g_count*len(js))
            p_tokens, kl_tokens, clipped_tokens = [], [], []
            for j in js:
                n, o, r = new[b][g][j], old[b][g][j], ref[b][g][j]
                ratio = math.exp(n-o)
                limited = max(1-CLIP, min(1+CLIP, ratio))
                p_tokens.append(-min(ratio*a, limited*a))
                x = r-n
                kl_tokens.append(math.exp(x)-x-1)
                clipped_tokens.append(int(ratio != limited))
                # min does not mean clipping every gradient just because the ratio is out of range.
                positive = a > 0
                stopped = (positive and ratio > 1+CLIP) or (not positive and ratio < 1-CLIP)
                branch = ("positive" if positive else "negative") + ("_clipped" if stopped else "_unclipped")
                branches[branch] += 1
                dp = 0. if stopped else -ratio*a
                dkl = 1. - math.exp(x)
                gradients[b][g][j] = normalization*(dp + BETA*dkl)
            policy.append(mean(p_tokens))
            kl.append(mean(kl_tokens))
            fraction.append(mean(clipped_tokens))
    policy_loss, kl_loss = mean(policy), mean(kl)
    return {
        "policy_loss": policy_loss, "kl": kl_loss, "loss": policy_loss+BETA*kl_loss,
        "clip_fraction": mean(fraction), "advantages": advantages, "gradients": gradients,
        "active_groups": len(active), "branches": branches,
    }


def fixture():
    rewards = [[1,0,0], [0,1,1], [1,1,1], [0,0,0]]
    lengths = [[3,2,1], [1,2,3], [1,3,2], [2,2,1]]
    mask = [[[j < n for j in range(3)] for n in row] for row in lengths]
    ratios = [
        [[1.5,.6,1.05], [.6,1.4,1.], [1.1,1.,1.]],
        [[1.6,1.,1.], [1.5,.9,1.], [.55,1.1,1.3]],
        [[1.,1.,1.]]*3, [[1.,1.,1.]]*3,
    ]
    old, new, ref = [], [], []
    for b in range(4):
        old_row, new_row, ref_row = [], [], []
        for g in range(3):
            old_c, new_c, ref_c = [], [], []
            for j in range(3):
                n = -6. + .2*g + .03*j
                o = n-math.log(ratios[b][g][j])
                r = n + (-1)**(g+j) * .31
                if b >= 2:
                    # a ratio that would overflow exp in float64 if this uniform group were processed.
                    o = -1000.
                if not mask[b][g][j]:
                    # poisonous padding; it must stay completely absent from every computation and gradient.
                    n, o, r = float("nan"), float("-inf"), float("inf")
                new_c.append(n); old_c.append(o); ref_c.append(r)
            old_row.append(old_c); new_row.append(new_c); ref_row.append(ref_c)
        old.append(old_row); new.append(new_row); ref.append(ref_row)
    return new,old,ref,mask,rewards,lengths


def compare():
    new, old, ref, mask, rewards, lengths = fixture()
    calculated = oracle(new,old,ref,mask,rewards)
    require(all(v > 0 for v in calculated["branches"].values()), "all clipping branches covered")
    require(calculated["kl"] > 0, "nonzero KL fixture")
    n,o,r = [torch.tensor(t, dtype=torch.float64, requires_grad=True) for t in (new,old,ref)]
    rew = torch.tensor(rewards,dtype=torch.float64,requires_grad=True)
    m = torch.tensor(mask,dtype=torch.bool)
    result = grpo_objective(n,o,r,m,rew,clip_epsilon=CLIP,beta=BETA,adv_epsilon=EPS)
    torch_values = {name:float(getattr(result,name).detach().item()) for name in ("loss","policy_loss","kl")}
    torch_values["clip_fraction"] = result.clip_fraction
    scalar_deltas = {k:abs(v-calculated[k]) for k,v in torch_values.items()}
    require(max(scalar_deltas.values()) <= VALUE_TOL, f"scalar delta: {scalar_deltas}")
    require(result.active_groups == calculated["active_groups"] == 2 and result.total_groups == 4,
            "mixed group count")
    a_error = (torch.tensor(calculated["advantages"],dtype=torch.float64)-result.advantages).abs().max().item()
    require(a_error <= VALUE_TOL, "advantage delta")
    result.loss.backward()
    require(o.grad is None and r.grad is None and rew.grad is None, "detach old/reference/reward")
    grad = n.grad
    require(torch.isfinite(grad).all().item(), "finite gradients")
    grad_analytic = torch.tensor(calculated["gradients"],dtype=torch.float64)
    grad_delta = (grad-grad_analytic).abs().max().item()
    require(grad_delta <= GRAD_TOL, "analytic gradient mismatch")
    require((grad[~m] == 0).all().item() and (grad[2:] == 0).all().item(), "pad/uniform leakage")

    fd_error, checked = 0.,0
    for b in range(len(new)):
        for g in range(len(new[b])):
            for j in range(len(new[b][g])):
                if not mask[b][g][j]:
                    continue
                plus, minus = deepcopy(new), deepcopy(new)
                plus[b][g][j] += H
                minus[b][g][j] -= H
                fd = (oracle(plus,old,ref,mask,rewards)["loss"] -
                      oracle(minus,old,ref,mask,rewards)["loss"])/(2*H)
                delta = abs(fd-grad[b,g,j].item())
                fd_error = max(fd_error,delta)
                checked += 1
    require(fd_error <= FD_TOL, "finite difference mismatch")
    # an independent check of the origin ratio=1 and the complete absence of the signal.
    orig = torch.full((2,3,2),-4.,dtype=torch.float64,requires_grad=True)
    om = torch.ones_like(orig,dtype=torch.bool)
    zero = grpo_objective(orig,orig.detach(),orig.detach(),om,torch.tensor([[0,0,0],[1,1,1]]))
    require(zero.loss is None and zero.kl is None and zero.active_groups == 0,
            "all-uniform no-signal sentinel")
    unit = grpo_objective(orig,orig.detach(),orig.detach(),om,torch.tensor([[0,1,0],[1,0,1]]))
    require(abs(unit.loss.item()) <= VALUE_TOL and unit.kl.item()==0 and unit.clip_fraction==0,
            "ratio-one objective")
    unit.loss.backward()
    require(orig.grad.abs().max().item() > 0, "ratio-one gradient should not vanish")
    return {
        "chapter":28,"status":"PASS","method":"Python math scalar oracle, analytic derivatives, central finite differences, FP64 PyTorch autograd",
        "fixture":{"shape":[4,3,3],"rewards":rewards,"lengths":lengths,
                   "pad_nonfinite_injected":True,"uniform_exp_overflow_injected":True},
        "settings":{"clip_epsilon":CLIP,"beta":BETA,"adv_epsilon":EPS,"finite_difference_h":H},
        "tolerance":{"values_abs":VALUE_TOL,"analytic_gradient_abs":GRAD_TOL,"finite_difference_abs":FD_TOL},
        "oracle":{k:v for k,v in calculated.items() if k != "gradients"},
        "torch":torch_values,"scalar_absolute_deltas":scalar_deltas,
        "advantage_max_abs_delta":a_error,"analytic_gradient_max_abs_delta":grad_delta,
        "finite_difference_max_abs_delta":fd_error,"finite_difference_coordinates":checked,
        "masked_and_uniform_gradient_zero":True,"old_reference_reward_detached":True,
        "all_uniform_returns_none":True,"ratio_one_zero_loss_nonzero_gradient":True,
        "real_data_accessed":False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"artifacts/ch28_grpo_oracle.json")
    args = p.parse_args()
    result = compare()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                           encoding="utf-8")
    print("loss",result["torch"]["loss"],"KL",result["torch"]["kl"])
    print("scalar max abs delta",max(result["scalar_absolute_deltas"].values()))
    print("analytic gradient max abs delta",result["analytic_gradient_max_abs_delta"])
    print("finite difference max abs delta",result["finite_difference_max_abs_delta"])
    print("PASS independent CH28 GRPO FP64 objective and gradient oracle")
    print("SHA-256",sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
