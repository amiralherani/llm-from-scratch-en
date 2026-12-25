"""An independent audit of the masked CE loss and two AdamW steps on a small model.

We use the CH10 path only to compute the logits and the Jacobian. The loss, its gradient
vector, clipping, the moments and the AdamW update below are scalar, with Python loops.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import masked_next_token_nll, train_classical_epoch
from arabic_llm.tensor_batch import IGNORE_INDEX, collate_content_ids

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-12


def scalar_ce(logits, labels):
    """The CE sum and its derivative vector on lists that do not depend on Torch operators."""
    losses, grads, count = [], [], 0
    for values, targets in zip(logits, labels):
        rows = []
        for row, target in zip(values, targets):
            if target == IGNORE_INDEX:
                rows.append([0.0] * len(row))
                continue
            top = max(row)
            exps = [math.exp(x - top) for x in row]
            mass = math.fsum(exps)
            losses.append((top - row[target]) + math.log(mass))
            rows.append([x / mass - int(j == target) for j, x in enumerate(exps)])
            count += 1
        grads.append(rows)
    return math.fsum(losses), count, grads


def loss_audit():
    values = [[[1., -3., 2., 0.], [1000., 999., -1000., 0.], [-4., 2., 8., 3.]],
              [[-3., 2., 1., -2.], [-1000., -1001., -1002., -1003.], [3., 3., 3., 3.]]]
    targets = [[2, 1, IGNORE_INDEX], [0, 1, IGNORE_INDEX]]
    loss_ref, count_ref, grad_ref = scalar_ce(values, targets)
    logits = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor(targets, dtype=torch.long)
    loss, count = masked_next_token_nll(logits, labels)
    loss.backward()
    loss_diff = abs(loss.item() - loss_ref)
    grad_diff = (logits.grad - torch.tensor(grad_ref, dtype=torch.float64)).abs().max().item()
    ignored_grad = logits.grad[labels == IGNORE_INDEX].abs().max().item()
    assert count == count_ref == 4
    assert loss_diff <= TOLERANCE and grad_diff <= TOLERANCE and ignored_grad == 0.
    return dict(valid_targets=count, ignored_rows=2, scalar_nll_sum=loss_ref,
                implementation_nll_sum=loss.item(), max_abs_loss_error=loss_diff,
                max_abs_logit_gradient_error=grad_diff, ignored_gradient_max_abs=ignored_grad)


def adamw_audit():
    cfg = ClassicalConfig(vocab_size=260, max_context=8, embedding_dim=4,
                          num_heads=2, hidden_dim=6, num_layers=1, pad_id=256)
    actual = ClassicalDecoderLM(cfg, seed=1973, dtype=torch.float64)
    reference = ClassicalDecoderLM(cfg, seed=1973, dtype=torch.float64)
    act_params = dict(actual.named_parameters())
    ref_params = dict(reference.named_parameters())
    lr, beta1, beta2, eps, decay, clip = 0.004, 0.8, 0.93, 1e-8, 0.07, 0.12
    optimizer = torch.optim.AdamW(actual.parameters(), lr=lr, betas=(beta1, beta2),
                                  eps=eps, weight_decay=decay, foreach=False, fused=False)
    first = {n: [0.0] * p.numel() for n,p in ref_params.items()}
    second = {n: [0.0] * p.numel() for n,p in ref_params.items()}
    batches = [
        collate_content_ids([[2, 7, 8], [1]], vocab_size=260, max_context=8),
        collate_content_ids([[4], [2, 1, 9, 7]], vocab_size=260, max_context=8),
    ]
    history = []
    for step, batch in enumerate(batches, 1):
        reference.zero_grad(set_to_none=True)
        logits = reference(batch.input_ids, valid_mask=batch.valid_mask)
        loss_ref, count, grad_ref = scalar_ce(logits.detach().tolist(), batch.labels.tolist())
        # CE is derived analytically, then we propagate its vector through the CH10 graph checked earlier.
        logits.backward(torch.tensor(grad_ref, dtype=torch.float64) / count)
        gradients = {n: p.grad.detach().flatten().tolist() for n, p in ref_params.items()}
        norm = math.sqrt(math.fsum(x*x for row in gradients.values() for x in row))
        # epsilon=1e-6 is the clip_grad_norm_ convention, not AdamW's own epsilon.
        factor = min(1., clip / (norm + 1e-6))
        with torch.no_grad():
            for name, param in ref_params.items():
                updated = []
                for j, (w, g) in enumerate(zip(param.flatten().tolist(), gradients[name])):
                    g *= factor
                    m = first[name][j] = beta1*first[name][j] + (1-beta1)*g
                    v = second[name][j] = beta2*second[name][j] + (1-beta2)*g*g
                    m_hat = m / (1-beta1**step)
                    v_hat = v / (1-beta2**step)
                    updated.append(w*(1-lr*decay) - lr*m_hat/(math.sqrt(v_hat)+eps))
                param.copy_(torch.tensor(updated, dtype=torch.float64).reshape(param.shape))
        stats = train_classical_epoch(actual, [batch], optimizer, gradient_clip=clip)
        per_parameter = {}
        for name, param in act_params.items():
            state = optimizer.state[param]
            m_ref = torch.tensor(first[name], dtype=torch.float64).reshape(param.shape)
            v_ref = torch.tensor(second[name], dtype=torch.float64).reshape(param.shape)
            per_parameter[name] = {
                "numel": param.numel(),
                "max_abs_weight_error": (param-ref_params[name]).detach().abs().max().item(),
                "max_abs_first_moment_error": (state["exp_avg"]-m_ref).abs().max().item(),
                "max_abs_second_moment_error": (state["exp_avg_sq"]-v_ref).abs().max().item(),
            }
        record = dict(step=step, target_tokens=count, reference_nll_sum=loss_ref,
                      actual_nll_sum=stats["nll_sum"], max_abs_nll_error=abs(stats["nll_sum"]-loss_ref),
                      reference_gradient_norm=norm, actual_gradient_norm=stats["gradient_norm_max"],
                      max_abs_norm_error=abs(stats["gradient_norm_max"]-norm),
                      clip_factor=factor, clipped_steps=stats["clipped_steps"],
                      parameter_elements=sum(p.numel() for p in act_params.values()),
                      parameter_tensors=len(act_params), per_parameter=per_parameter)
        for key in ("max_abs_weight_error", "max_abs_first_moment_error", "max_abs_second_moment_error"):
            record[key] = max(v[key] for v in per_parameter.values())
        assert count == stats["target_tokens"]
        assert stats["optimizer_steps"] == 1 and stats["clipped_steps"] == 1 and factor < 1
        for key in ("max_abs_weight_error", "max_abs_first_moment_error",
                    "max_abs_second_moment_error", "max_abs_nll_error", "max_abs_norm_error"):
            assert record[key] <= TOLERANCE, (step,key,record[key])
        history.append(record)
    return dict(lr=lr, betas=[beta1,beta2], eps=eps, weight_decay=decay,
                gradient_clip=clip, clip_denominator_epsilon=1e-6, history=history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/ch11_scalar_audit.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = dict(status="PASS", dtype="float64", tolerance=TOLERANCE,
                  loss_audit=loss_audit(), adamw_audit=adamw_audit(),
                  limitation="CH10 forward/autograd Jacobian reused; CE logits derivative, clipping, moments and weight update are independently computed with scalar Python math.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    ce = report["loss_audit"]
    print(f"PASS scalar CE: loss error={ce['max_abs_loss_error']:.6g}, logit grad error={ce['max_abs_logit_gradient_error']:.6g}, ignored grad={ce['ignored_gradient_max_abs']:.6g}")
    for s in report["adamw_audit"]["history"]:
        print(f"PASS AdamW step={s['step']}: {s['parameter_elements']} elements ({s['parameter_tensors']} tensors), weight error={s['max_abs_weight_error']:.6g}, m error={s['max_abs_first_moment_error']:.6g}, v error={s['max_abs_second_moment_error']:.6g}, clip={s['clip_factor']:.6g}")


if __name__ == "__main__":
    main()
