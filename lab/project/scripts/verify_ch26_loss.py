"""CH26: an independent numeric reference for the preference loss on train/val only.

We restore the model from the runner's frozen link, but we do not call evaluate_dpo,
sequence_logprobs or dpo_terms. The positions are derived from the origin's limits, using
FP64 logsumexp - logit for the token, then an independent softplus in the math.log1p form.
"""
from __future__ import annotations

import argparse
import math
from hashlib import sha256
import json
from pathlib import Path
import torch

from run_ch23 import require, file_meta, write_json
from run_ch26 import ROOT, CHECKPOINT, REPORT, prepare, make_binding, CONFIG_SHA256
from verify_ch25_loss import independent_layout, nll_values
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.dpo_checkpoint import load_dpo_checkpoint

ORACLE = "ch26_loss_oracle.json"
LOGP_MEAN_TOL = 3e-5
LOSS_MEAN_TOL = 5e-6
MARGIN_MEAN_TOL = 2e-5
PADDING_TOKEN_TOL = 2e-5
EXPECTED_COUNTS = {"train": 24, "val": 8}


def independent_load(prepared, artifacts):
    """Check the link and the selection from outside the checkpoint, without the built-in DPO evaluation."""
    report = json.loads((artifacts/REPORT).read_bytes())
    require(report["chapter"] == 26 and report["status"] == "PASS" and
            report["config_sha256"] == CONFIG_SHA256 and report["config"] == prepared["cfg"] and
            report["frozen_data"] == prepared["frozen"] and
            report["initial_model_sha256"] == prepared["initial_sha"], "CH26 report provenance")
    observations = report["run"]["observations"]
    require([o["epoch"] for o in observations] == list(range(prepared["cfg"]["epochs"]+1)),
            "CH26 observation epochs")
    for o in observations:
        value = o["val"]["mean_loss"]
        require(type(value) in (int,float) and math.isfinite(value) and value >= 0,
                "finite held validation loss")
    # the baseline is not a competing checkpoint; the first training epoch reaches the smaller value.
    best = min(observations[1:], key=lambda o:(o["val"]["mean_loss"], o["epoch"]))
    checkpoint = report["checkpoint"]
    require(checkpoint["selected_epoch"] == best["epoch"], "chosen training epoch")
    meta = file_meta(artifacts/CHECKPOINT)
    require(meta["sha256"] == checkpoint["sha256"] and meta["bytes"] == checkpoint["bytes"],
            "checkpoint file metadata")
    binding = make_binding(prepared, best)
    require(binding.to_dict() == checkpoint["binding"], "checkpoint binding")
    model = load_dpo_checkpoint(artifacts/CHECKPOINT, binding,
        tokenizer_path=ROOT/prepared["cfg"]["references"]["tokenizer"]["path"])
    require(model_digest(model) == checkpoint["model_sha256"], "loaded DPO weight digest")
    return model, report, best


def branch_scores(model, batch):
    """A direct pass; FP64 computation for each token, then an independent sum for each answer."""
    v = model.config.vocab_size
    x, y, seg, pos, valid, mask = independent_layout(batch.encodings, v)
    for actual, expected in ((x,batch.input_ids), (y,batch.target_ids),
                             (seg,batch.segment_ids), (pos,batch.position_ids),
                             (valid,batch.valid_mask), (mask,batch.assistant_candidate_mask)):
        require(torch.equal(actual,expected), "independent preference branch layout mismatch")
    z = model(x, segment_ids=seg, position_ids=pos, valid_mask=valid)
    rows = []
    max_delta = 0.0
    for i, enc in enumerate(batch.encodings):
        length = len(enc.ids) - 1
        indices = torch.nonzero(mask[i], as_tuple=True)[0]
        require(indices.numel() > 1 and indices[-1].item() == length-1 and
                y[i,indices[-1]].item() == 258 and
                int(((y[i] == 258) & mask[i]).sum().item()) == 1 and
                len(indices) == length-indices[0].item(), "final assistant and single EOS coverage")
        # independence from pad and from log_softmax; we rerun a single row without padding.
        padded = nll_values(z[i:i+1], y[i:i+1], mask[i:i+1], v)
        xr, yr = x[i:i+1,:length], y[i:i+1,:length]
        zr = model(xr, segment_ids=torch.zeros_like(xr),
                   position_ids=torch.arange(length)[None,:],
                   valid_mask=torch.ones_like(xr,dtype=torch.bool))
        unpadded = nll_values(zr, yr, mask[i:i+1,:length], v)
        require(padded.shape == unpadded.shape, "padded/unpadded target count")
        delta = (padded - unpadded).abs().max().item()
        require(delta <= PADDING_TOKEN_TOL, f"padding token NLL difference: {delta}")
        max_delta = max(delta, max_delta)
        rows.append({"logp": -math.fsum(padded.tolist()), "targets": int(indices.numel()),
                     "prefix_ids": list(enc.ids[:indices[0].item()+1])})
    return rows, max_delta


def metrics(rows, batches, beta):
    """softplus(-margin) = max(-margin,0)+log1p(exp(-abs(margin)))."""
    count = len(rows)
    require(count > 0, "empty DPO oracle")
    for row in rows:
        row["policy_gap"] = row["policy_chosen_logp"] - row["policy_rejected_logp"]
        row["reference_gap"] = row["reference_chosen_logp"] - row["reference_rejected_logp"]
        margin = beta * (row["policy_gap"] - row["reference_gap"])
        row["margin"] = margin
        row["loss"] = max(-margin, 0.) + math.log1p(math.exp(-abs(margin)))
    wins = sum(r["margin"] > 0 for r in rows)
    ties = sum(r["margin"] == 0 for r in rows)
    total = math.fsum(r["loss"] for r in rows)
    fields = ("margin", "policy_gap", "reference_gap", "policy_chosen_logp",
              "policy_rejected_logp", "reference_chosen_logp", "reference_rejected_logp")
    return {"pair_count":count, "sum_loss":total, "mean_loss":total/count,
            "accuracy":(wins+0.5*ties)/count, "chosen_win_count":wins, "tie_count":ties,
            **{"mean_"+f:math.fsum(r[f] for r in rows)/count for f in fields}, "batches":batches}


def compare_metrics(actual, reported):
    require(set(actual) == set(reported), "DPO metrics field inventory")
    exact = {"pair_count","batches","accuracy","chosen_win_count","tie_count"}
    delta = {}
    for key,value in actual.items():
        if key in exact:
            require(value == reported[key], f"DPO oracle {key} mismatch")
        else:
            diff = abs(value-reported[key])
            if key == "sum_loss":
                tol = LOSS_MEAN_TOL * actual["pair_count"]
            elif key == "mean_loss":
                tol = LOSS_MEAN_TOL
            elif key == "mean_margin":
                tol = MARGIN_MEAN_TOL
            else:
                tol = LOGP_MEAN_TOL
            require(diff <= tol, f"DPO oracle {key} difference {diff} > {tol}")
            delta[key] = diff
    return delta


@torch.inference_mode()
def evaluate_independent(policy, reference, batches, reported, split, beta):
    require(split in EXPECTED_COUNTS, "only train/val numerical audit")
    rows, max_delta = [], 0.
    for batch in batches:
        pc, d1 = branch_scores(policy, batch.chosen)
        pr, d2 = branch_scores(policy, batch.rejected)
        rc, d3 = branch_scores(reference, batch.chosen)
        rr, d4 = branch_scores(reference, batch.rejected)
        max_delta = max(max_delta, d1,d2,d3,d4)
        require(len(pc) == len(pr) == len(rc) == len(rr) == len(batch.record_ids),
                "DPO oracle pair rows")
        for rid,a,b,c,d in zip(batch.record_ids,pc,pr,rc,rr):
            require(a["prefix_ids"] == b["prefix_ids"] == c["prefix_ids"] == d["prefix_ids"],
                    "independent chosen/rejected prompt equality")
            require(a["targets"] == c["targets"] and b["targets"] == d["targets"],
                    "reference/policy target count")
            rows.append({"id":rid, "chosen_targets":a["targets"], "rejected_targets":b["targets"],
                         "policy_chosen_logp":a["logp"], "policy_rejected_logp":b["logp"],
                         "reference_chosen_logp":c["logp"], "reference_rejected_logp":d["logp"]})
    actual = metrics(rows,len(batches),beta)
    require(actual["pair_count"] == EXPECTED_COUNTS[split], "frozen DPO split count")
    require(len({row["id"] for row in rows}) == len(rows), "oracle duplicate pair IDs")
    return {"oracle":actual, "reported":reported, "abs_delta":compare_metrics(actual,reported),
            "max_per_token_abs_delta_padded_vs_unpadded":max_delta,
            "chosen_targets":sum(r["chosen_targets"] for r in rows),
            "rejected_targets":sum(r["rejected_targets"] for r in rows),
            "pairs":rows}


def audit_policy(policy, reference, prepared, observation):
    require(set(prepared["fixed_batches"]) == set(EXPECTED_COUNTS), "train/val only")
    require(policy is not reference and not any(p.requires_grad or p.grad is not None
                for p in reference.parameters()) and not any(m.training for m in reference.modules()),
            "frozen reference")
    policy_storage = {p.untyped_storage().data_ptr() for p in policy.parameters()}
    require(not any(p.untyped_storage().data_ptr() in policy_storage for p in reference.parameters()),
            "storage-disjoint reference")
    before_policy,before_reference = model_digest(policy),model_digest(reference)
    flags = [(m,m.training) for net in (policy,reference) for m in net.modules()]
    grads = [(p,None if p.grad is None else p.grad.clone(),p.requires_grad)
             for net in (policy,reference) for p in net.parameters()]
    rng = torch.random.get_rng_state().clone()
    try:
        policy.eval()
        # the reference is already in eval; we do not change it.
        result = {s:evaluate_independent(policy,reference,prepared["fixed_batches"][s],
                             observation[s],s,prepared["cfg"]["beta"]) for s in EXPECTED_COUNTS}
    finally:
        for module,mode in flags:
            module.training = mode
    after_policy,after_reference = model_digest(policy),model_digest(reference)
    require(before_policy == after_policy and before_reference == after_reference, "oracle mutated weights")
    require(torch.equal(rng,torch.random.get_rng_state()), "oracle mutated global torch RNG")
    require(all(m.training == old for m,old in flags), "oracle mutated module modes")
    require(all(p.requires_grad == req and
                (p.grad is None if g is None else p.grad is not None and torch.equal(p.grad,g))
                for p,g,req in grads), "oracle mutated gradient or requires_grad")
    return {"epoch":observation["epoch"], "policy_sha256_before":before_policy,
            "policy_sha256_after":after_policy, "reference_sha256_before":before_reference,
            "reference_sha256_after":after_reference, "weights_unchanged":True,
            "reference_frozen":True, "modes_unchanged":True, "gradients_unchanged":True,
            "torch_rng_unchanged":True, "splits":result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    prepared = prepare()
    selected,report,obs = independent_load(prepared,args.artifacts)
    reference = prepared["reference"]
    base = audit_policy(prepared["policy"],reference,prepared,report["run"]["observations"][0])
    chosen = audit_policy(selected,reference,prepared,obs)
    require(base["policy_sha256_before"] == base["reference_sha256_before"] ==
            chosen["reference_sha256_before"] == prepared["initial_sha"] and
            chosen["policy_sha256_before"] == report["checkpoint"]["model_sha256"],
            "oracle model lineage")
    for split,info in base["splits"].items():
        m = info["oracle"]
        require(m["tie_count"] == m["pair_count"] and m["accuracy"] == 0.5 and
                m["mean_margin"] == 0. and m["mean_loss"] == math.log(2),
                "equal policy/reference log2 origin")
    record = {"chapter":26,"status":"PASS",
              "method":"reconstructed assistant spans/direct model FP32 forward; FP64 logsumexp subtract target; Python stable softplus, no DPO helpers",
              "included_splits":list(EXPECTED_COUNTS),"test_encoded":0,"test_forward_calls":0,
              "beta":prepared["cfg"]["beta"],
              "tolerance":{"mean_logprob_or_gap_abs":LOGP_MEAN_TOL,"mean_loss_abs":LOSS_MEAN_TOL,
                           "mean_margin_abs":MARGIN_MEAN_TOL,"per_token_padding_abs":PADDING_TOKEN_TOL},
              "base":base,"selected":chosen}
    output = args.output or args.artifacts/ORACLE
    write_json(output,record)
    for tag,model in (("base",base),("selected",chosen)):
        for s,info in model["splits"].items():
            m = info["oracle"]
            print(f"{tag} epoch={model['epoch']} {s} pairs={m['pair_count']} "
                  f"loss={m['mean_loss']:.9f} margin={m['mean_margin']:.9f} accuracy={m['accuracy']:.6f} "
                  f"loss_abs_delta={info['abs_delta']['mean_loss']:.3g} "
                  f"max_padded_delta={info['max_per_token_abs_delta_padded_vs_unpadded']:.3g}")
    print("PASS independent CH26 numerical oracle, weights unchanged, no test")
    print("SHA-256",sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
