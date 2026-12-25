"""CH18: exact target coverage, deterministic packing and isolated training loss."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from arabic_llm.classical_training import masked_next_token_nll
from arabic_llm.data_contract import load_frozen_data, CONTRACT_SHA256
from arabic_llm.model_config import load_model_config
from arabic_llm.modern_decoder import ModernDecoderLM
from arabic_llm.packed_data import (
    build_packed_dataset, collate_packed_rows, make_packed_loader, validate_packed_batch,
)
from arabic_llm.packed_decoder import PackedDecoderLM, packed_batch_nll
from arabic_llm.tensor_batch import IGNORE_INDEX
from arabic_llm.tokenizer import ByteBPETokenizer

CONFIG = ROOT / "configs/tensor/ch18.json"
CONFIG_SHA256 = "5cd5920c923bf657bae5fabb9e376d537715fc8cecf2cdbead403e5ea622de5f"


def digest(value):
    """A fixed fingerprint of the logical structure."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(payload).hexdigest()


def check_config():
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("CH18 experiment config SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["model_probe"]["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return cfg


def independent_documents(data, split):
    # we build the input/target pairs from the source directly, without packed_data.
    result = {}
    for doc in data.splits[split]:
        content = tuple(data.tokenizer.encode(doc.text))
        if set(content) & ByteBPETokenizer.SPECIAL_IDS:
            raise RuntimeError("special token in document content")
        full = (ByteBPETokenizer.BOS_ID, *content, ByteBPETokenizer.EOS_ID)
        if doc.id in result:
            raise RuntimeError("duplicate document ID")
        result[doc.id] = (full[:-1], full[1:])
    return result


def row_key(row):
    return tuple((s.doc_id, s.offset, s.length) for s in row.segments)


def independent_rows(segments, context, pack):
    rows, current, current_length = [], [], 0
    for segment in segments:
        length = segment[2]
        if current and (not pack or current_length + length > context):
            rows.append(tuple(current))
            current, current_length = [], 0
        current.append(segment)
        current_length += length
    if current:
        rows.append(tuple(current))
    return rows


def audit_dataset(dataset, docs, case, pack):
    context, chunk = case["context"], case["chunk_length"]
    expected = [(doc_id, start, min(chunk, len(y)-start))
                for doc_id, (x,y) in docs.items()
                for start in range(0, len(y), chunk)]
    observed, row_keys, targets = [], [], {}
    for row in dataset.rows:
        row_keys.append(row_key(row))
        if row.length != sum(s.length for s in row.segments) or not 1 <= row.length <= context:
            raise RuntimeError("row length contract mismatch")
        if not pack and len(row.segments) != 1:
            raise RuntimeError("unpacked row must contain one segment")
        for seg in row.segments:
            if seg.doc_id not in docs or seg.split != dataset.split:
                raise RuntimeError("segment outside selected split")
            x, y = docs[seg.doc_id]
            if seg.doc_target_count != len(y):
                raise RuntimeError("document target length mismatch")
            a, b = seg.offset, seg.offset + seg.length
            if tuple(seg.input_ids) != x[a:b] or tuple(seg.labels) != y[a:b]:
                raise RuntimeError("chunk does not match original shifted sequence")
            observed.append((seg.doc_id, a, seg.length))
            for j, (u, v) in enumerate(zip(seg.input_ids, seg.labels), start=a):
                address = (seg.doc_id, j)
                if address in targets:
                    raise RuntimeError("target provenance duplicated")
                targets[address] = (u, v)
    wanted = {(doc_id, j): (u,v) for doc_id, (x,y) in docs.items()
              for j, (u,v) in enumerate(zip(x,y))}
    if targets != wanted:
        raise RuntimeError("target identity/coverage mismatch")
    if observed != expected or row_keys != independent_rows(expected, context, pack):
        raise RuntimeError("segment order or next-fit packing mismatch")
    counts = len(wanted)
    bos_count = sum(u == ByteBPETokenizer.BOS_ID for u, _ in targets.values())
    eos_count = sum(v == ByteBPETokenizer.EOS_ID for _, v in targets.values())
    if bos_count != len(docs) or eos_count != len(docs):
        raise RuntimeError("BOS or EOS duplicated/dropped")
    rows_n = len(row_keys)
    return {
        "documents": len(docs), "content_tokens": counts-len(docs),
        "target_tokens": counts, "bos_inputs": bos_count, "eos_targets": eos_count,
        "segments": len(expected), "continuation_segments": sum(a > 0 for _,a,_ in observed),
        "split_documents": sum(len(y)>chunk for _,y in docs.values()),
        "rows": rows_n,
        "multi_segment_rows": sum(len(r.segments)>1 for r in dataset.rows),
        "multi_document_rows": sum(len({s.doc_id for s in r.segments})>1 for r in dataset.rows),
        "max_row_length": max(r.length for r in dataset.rows),
        "min_row_length": min(r.length for r in dataset.rows),
        "context_capacity_slots": rows_n*context,
        "context_capacity_utilization": counts/(rows_n*context),
        "target_pair_sha256": digest(sorted((a,b,u,v) for (a,b),(u,v) in targets.items())),
        "row_layout_sha256": digest(row_keys),
        "independent_next_fit_match": True, "all_targets_exactly_once": True,
    }


def audit_schedule(dataset, cfg, epoch):
    """We check the real batches and the B*T budget; we do not count only virtual slots."""
    import random
    kw = cfg["batching"]
    torch_rng = torch.random.get_rng_state().clone()
    python_rng = random.getstate()
    loader = make_packed_loader(dataset, seed=cfg["seed"], epoch=epoch, **kw)
    row_index = {row_key(row): i for i, row in enumerate(dataset.rows)}
    if len(row_index) != len(dataset):
        raise RuntimeError("row keys are not unique")
    trace, all_indices = [], []
    slots, total, attention_proxy, dense_allowed, segment_allowed = 0, 0, 0, 0, 0
    for batch in loader:
        validate_packed_batch(batch, max_context=dataset.context_length)
        b, t = batch.input_ids.shape
        if b > kw["max_batch_size"] or b*t > kw["max_slots"]:
            raise RuntimeError("batch budget violated")
        if batch.split != dataset.split:
            raise RuntimeError("mixed split batch")
        rows = list(batch.rows)
        indices = [row_index[row_key(row)] for row in rows]
        all_indices.extend(indices)
        targets = int(batch.valid_mask.sum().item())
        if targets != int((batch.labels != IGNORE_INDEX).sum().item()):
            raise RuntimeError("target and valid mask disagree")
        if targets != sum(row.length for row in rows):
            raise RuntimeError("collation dropped a valid target")
        # compare the tensors with the source of the pieces, including the IDs and positions.
        for i, row in enumerate(rows):
            start = 0
            for j, seg in enumerate(row.segments):
                end = start + seg.length
                if batch.input_ids[i, start:end].tolist() != list(seg.input_ids):
                    raise RuntimeError("collated input mismatch")
                if batch.labels[i, start:end].tolist() != list(seg.labels):
                    raise RuntimeError("collated target mismatch")
                if batch.segment_ids[i, start:end].tolist() != [j]*seg.length:
                    raise RuntimeError("collated segment mismatch")
                if batch.position_ids[i, start:end].tolist() != list(range(seg.length)):
                    raise RuntimeError("collated local position mismatch")
                segment_allowed += seg.length*(seg.length+1)//2
                start = end
            if start != row.length:
                raise RuntimeError("row not fully covered")
            dense_allowed += row.length*(row.length+1)//2
        trace.append({"row_indices": indices, "shape": [b,t],
                      "targets": targets, "slots": b*t})
        slots += b*t
        total += targets
        attention_proxy += b*t*t
    if Counter(all_indices) != Counter(range(len(dataset))):
        raise RuntimeError("epoch must visit each row exactly once")
    if total != sum(row.length for row in dataset.rows):
        raise RuntimeError("epoch must visit each target exactly once")
    if not torch.equal(torch_rng, torch.random.get_rng_state()) or python_rng != random.getstate():
        raise RuntimeError("data loader changed global RNG")
    return {
        "epoch": epoch, "batches": len(trace), "rows": len(all_indices),
        "targets": total, "slots": slots, "padding_slots": slots-total,
        "slot_utilization": total/slots,
        "largest_batch_slots": max(item["slots"] for item in trace),
        "largest_batch_rows": max(item["shape"][0] for item in trace),
        "logical_dense_score_elements_per_head": attention_proxy,
        "same_row_causal_pairs": dense_allowed,
        "allowed_segment_causal_pairs": segment_allowed,
        "forbidden_cross_segment_causal_pairs": dense_allowed-segment_allowed,
        "global_rng_unchanged": True, "schedule_sha256": digest(trace), "trace": trace,
    }


def dataset_arm(data, split, case, pack, cfg, docs):
    ds = build_packed_dataset(data, split, context_length=case["context"],
                              chunk_length=case["chunk_length"], pack=pack)
    audit = audit_dataset(ds, docs, case, pack)
    schedules = []
    for epoch in cfg["epochs"]:
        first = audit_schedule(ds, cfg, epoch)
        second = audit_schedule(ds, cfg, epoch)
        if first != second:
            raise RuntimeError("same seed/epoch did not replay exactly")
        first["same_epoch_replay_exact"] = True
        schedules.append(first)
    return {"pack": pack, "dataset": audit, "epochs": schedules,
            "epochs_differ": schedules[0]["schedule_sha256"] != schedules[1]["schedule_sha256"]}


def audit_all_data(data, cfg):
    records = []
    for split in cfg["splits"]:
        docs = independent_documents(data, split)
        for case in cfg["packing_cases"]:
            unpacked = dataset_arm(data, split, case, False, cfg, docs)
            packed = dataset_arm(data, split, case, True, cfg, docs)
            if unpacked["dataset"]["target_pair_sha256"] != packed["dataset"]["target_pair_sha256"]:
                raise RuntimeError("packed/unpacked target identity mismatch")
            if unpacked["dataset"]["segments"] != packed["dataset"]["segments"]:
                raise RuntimeError("packed/unpacked differ in segment boundaries")
            for a,b in zip(unpacked["epochs"], packed["epochs"]):
                if a["targets"] != b["targets"] or a["allowed_segment_causal_pairs"] != b["allowed_segment_causal_pairs"]:
                    raise RuntimeError("packed/unpacked differ in permitted histories")
            u,p = unpacked["epochs"][0], packed["epochs"][0]
            records.append({
                "split": split, **case, "unpacked": unpacked, "packed": packed,
                "epoch0": {
                    "rows_saved": unpacked["dataset"]["rows"]-packed["dataset"]["rows"],
                    "slots_saved": u["slots"]-p["slots"],
                    "batches_saved": u["batches"]-p["batches"],
                    "dense_score_element_ratio_packed_over_unpacked":
                        p["logical_dense_score_elements_per_head"]/u["logical_dense_score_elements_per_head"],
                    "padding_slots_saved": u["padding_slots"]-p["padding_slots"],
                },
            })
            print(f"PASS {split} C={case['context']} chunk={case['chunk_length']}: "
                  f"targets={p['targets']} rows={unpacked['dataset']['rows']}->{packed['dataset']['rows']} "
                  f"batches={u['batches']}->{p['batches']} slots={u['slots']}->{p['slots']}", flush=True)
    return records


def _compare(a,b,*,atol,rtol):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    return float((a.detach().double()-b.detach().double()).abs().max().item())


def _isolated_forward(model, rows):
    pieces, losses, count = [], [], 0
    for i,row in enumerate(rows):
        start = 0
        for j,s in enumerate(row.segments):
            x = torch.tensor([s.input_ids], dtype=torch.long)
            y = torch.tensor([s.labels], dtype=torch.long)
            z = model(x)
            loss,n = masked_next_token_nll(z,y)
            pieces.append((i,j,start,start+s.length,z))
            losses.append(loss)
            count += n
            start += s.length
    return pieces, torch.stack(losses).sum(), count


def model_probe(data,cfg):
    probe = cfg["model_probe"]
    model_config = load_model_config(ROOT / probe["profile"],
                                     tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
    if model_config.vocab_size != data.tokenizer.vocab_size:
        raise RuntimeError("vocabulary mismatch")
    ds = build_packed_dataset(data,"train",context_length=probe["context_length"],
                              chunk_length=probe["chunk_length"],pack=True)
    # a real row from two different documents, and another row of a different length to produce PAD.
    first_idx = next(i for i,row in enumerate(ds.rows) if
                     len({s.doc_id for s in row.segments})>1 and row.segments[0].length>=2)
    first_row = ds.rows[first_idx]
    second_idx = next(i for i,row in enumerate(ds.rows)
                      if i != first_idx and row.length != first_row.length)
    rows = (first_row,ds.rows[second_idx])
    def collate(selected):
        return collate_packed_rows(selected,vocab_size=ds.vocab_size,
                                   max_context=ds.context_length,split="train")
    batch = collate(rows)
    validate_packed_batch(batch,max_context=ds.context_length)
    ref = ModernDecoderLM(model_config,seed=probe["seed"],dtype=torch.float64)
    candidate = PackedDecoderLM(model_config,seed=probe["seed"],
                                dtype=torch.float64,backend="sdpa_math")
    ref_state,candidate_state = ref.state_dict(),candidate.state_dict()
    if list(ref_state) != list(candidate_state) or any(
            not torch.equal(a,candidate_state[k]) for k,a in ref_state.items()):
        raise RuntimeError("initial state/keys differ")
    if not (ref.lm_head_weight is ref.token_embedding.weight and
            candidate.lm_head_weight is candidate.token_embedding.weight):
        raise RuntimeError("weight tie lost")
    initial = {k:v.detach().clone() for k,v in candidate_state.items()}
    tol = {"atol":probe["atol"],"rtol":probe["rtol"]}
    v = model_config.vocab_size
    with torch.no_grad():
        orig = candidate.forward_batch(batch)
        # change a content token inside the first segment while keeping the offset.
        victim = first_row.segments[0]
        pos = 1
        original_token = victim.input_ids[pos]
        replacement = next(i for i in range(v) if i != original_token and
                           i not in ByteBPETokenizer.SPECIAL_IDS)
        changed_inputs,changed_labels = list(victim.input_ids),list(victim.labels)
        if changed_labels[pos-1] != original_token:
            raise RuntimeError("victim violates shift")
        changed_inputs[pos],changed_labels[pos-1] = replacement,replacement
        changed = replace(victim,input_ids=tuple(changed_inputs),labels=tuple(changed_labels))
        perturbed = replace(first_row,segments=(changed,*first_row.segments[1:]))
        other = candidate.forward_batch(collate((perturbed,rows[1])))
        affected_delta = float((orig[0,:victim.length]-other[0,:victim.length]).abs().max())
        if affected_delta <= 1e-6:
            raise RuntimeError("perturbation not effective")
        untouched = batch.valid_mask.clone()
        untouched[0,:victim.length] = False
        cross_error = _compare(orig[untouched],other[untouched],**tol)
        if not bool(untouched[0].any()):
            raise RuntimeError("cross-document isolation not exercised")
    # the loss is weighted by the number of targets, not by the mean over segments.
    logits = candidate.forward_batch(batch)
    nll,count = masked_next_token_nll(logits,batch.labels)
    with torch.no_grad():
        check_loss,check_count = packed_batch_nll(candidate,batch)
    _compare(nll,check_loss,**tol)
    if check_count != count:
        raise RuntimeError("packed loss helper count mismatch")
    pieces,ref_nll,ref_count = _isolated_forward(ref,rows)
    if count != ref_count or count != int(batch.valid_mask.sum()):
        raise RuntimeError("model probe target counts differ")
    per_segment = []
    for i,j,start,end,z in pieces:
        err = _compare(logits[i:i+1,start:end],z,**tol)
        per_segment.append({"row":i,"segment":j,"doc_id":rows[i].segments[j].doc_id,
                            "offset":rows[i].segments[j].offset,
                            "length":end-start,"logits_max_abs_error":err})
    max_logits_error = max(x["logits_max_abs_error"] for x in per_segment)
    loss_error = _compare(nll,ref_nll,**tol)
    pad_logits = logits[~batch.valid_mask]
    if pad_logits.numel()==0 or torch.count_nonzero(pad_logits).item():
        raise RuntimeError("missing PAD probe or nonzero PAD logits")
    mean_a,mean_b = ref_nll/ref_count,nll/count
    ref_value,cand_value = float(mean_a.detach()),float(mean_b.detach())
    mean_a.backward()
    mean_b.backward()
    ref_params,cand_params = dict(ref.named_parameters()),dict(candidate.named_parameters())
    grad_errors = []
    for name,a in ref_params.items():
        b = cand_params[name]
        if a.grad is None or b.grad is None:
            raise RuntimeError("missing gradient")
        grad_errors.append(_compare(a.grad,b.grad,**tol))
    hyper = dict(probe["adamw"])
    hyper["betas"] = tuple(hyper["betas"])
    oa = torch.optim.AdamW(ref.parameters(),**hyper,foreach=False,fused=False)
    ob = torch.optim.AdamW(candidate.parameters(),**hyper,foreach=False,fused=False)
    oa.step()
    ob.step()
    updated_errors,m_errors,v_errors = [],[],[]
    for name,a in ref_params.items():
        b = cand_params[name]
        updated_errors.append(_compare(a,b,**tol))
        sa,sb = oa.state[a],ob.state[b]
        if sa["step"].item()!=1 or sb["step"].item()!=1:
            raise RuntimeError("diagnostic update step != 1")
        m_errors.append(_compare(sa["exp_avg"],sb["exp_avg"],**tol))
        v_errors.append(_compare(sa["exp_avg_sq"],sb["exp_avg_sq"],**tol))
    change = max(float((a-initial[k]).abs().max().item())
                 for k,a in candidate.state_dict().items())
    if change <= 0:
        raise RuntimeError("no weight update")
    with torch.no_grad():
        post_logits = candidate.forward_batch(batch)
        post_pieces,post_nll,post_count = _isolated_forward(ref,rows)
        if post_count != count:
            raise RuntimeError("updated target count mismatch")
        post_error = max(_compare(post_logits[i:i+1,start:end],z,**tol)
                         for i,j,start,end,z in post_pieces)
        new_nll,_ = masked_next_token_nll(post_logits,batch.labels)
        new_loss = float(new_nll/count)
        post_loss_error = _compare(new_nll,post_nll,**tol)
    print(f"PASS isolated pack probe targets={count} logits={max_logits_error:.3g} "
          f"grad={max(grad_errors):.3g} update={max(updated_errors):.3g} "
          f"cross-doc={cross_error:.3g}",flush=True)
    return {
        "device":probe["device"],"dtype":probe["dtype"],"backend":"sdpa_math",
        "split":"train",
        "reference":"CH16 ModernDecoderLM separate forward per exactly identical segment",
        "context_length":ds.context_length,"chunk_length":ds.chunk_length,
        "shape":list(batch.input_ids.shape),"logits_shape":list(logits.shape),
        "selected_packed_row_indices":[first_idx,second_idx],
        "row_lengths":batch.lengths.tolist(),"segments":per_segment,
        "target_count":count,"padding_count":int((~batch.valid_mask).sum()),
        "param_count":sum(p.numel() for p in candidate.parameters()),
        "state_dict_keys":len(candidate_state),"weights_tied":True,
        "initial_state_bit_equal":True,"logits_max_abs_error":max_logits_error,
        "sum_loss_max_abs_error":loss_error,"reference_mean_nll":ref_value,
        "packed_mean_nll":cand_value,"pad_logits_exact_zero":True,
        "gradient_max_abs_error":max(grad_errors),
        "adamw_updated_weight_max_abs_error":max(updated_errors),
        "adamw_moment1_max_abs_error":max(m_errors),"adamw_moment2_max_abs_error":max(v_errors),
        "max_weight_change":change,"post_step_logits_max_abs_error":post_error,
        "post_step_sum_loss_max_abs_error":post_loss_error,
        "post_step_packed_mean_nll":new_loss,"steps_per_arm":1,
        "cross_document_probe":{
            "affected_row":0,"affected_segment":0,"document":victim.doc_id,
            "original_token":original_token,"replacement_token":replacement,
            "changed_segment_logits_max_delta":affected_delta,
            "untouched_segment_logits_max_abs_error":cross_error,
            "untouched_tokens_in_same_row":int(untouched[0].sum()),
            "untouched_valid_tokens_total":int(untouched.sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args = parser.parse_args()
    cfg = check_config()
    data = load_frozen_data(ROOT)
    split_ids = {name:{d.id for d in docs} for name,docs in data.splits.items()}
    groups = {name:{d.group_id for d in docs} for name,docs in data.splits.items()}
    for a,b in (("train","val"),("train","test"),("val","test")):
        if split_ids[a]&split_ids[b] or groups[a]&groups[b]:
            raise RuntimeError("frozen split overlap")
    report = {
        "chapter":18,"status":"PASS","config_sha256":CONFIG_SHA256,"config":cfg,
        "environment":{"python":sys.version.split()[0],"torch":torch.__version__,
                       "device":"cpu","torch_threads":torch.get_num_threads(),
                       "torch_interop_threads":torch.get_num_interop_threads()},
        "frozen_data":{
            "contract_sha256":CONTRACT_SHA256,"artifact_hashes":dict(data.hashes),
            "split_document_counts":{k:len(v) for k,v in split_ids.items()},
            "split_id_sha256":{k:digest(sorted(v)) for k,v in split_ids.items()},
            "split_group_counts":{k:len(v) for k,v in groups.items()},
            "disjoint_document_and_group_ids":True,
            "test_policy":"Hash and metadata only. No test tokenization or model scoring.",
        },
        "data_cases":audit_all_data(data,cfg),"model_probe":model_probe(data,cfg),
        "notes":[
            "All slot and score-pair metrics are logical counts, not time or peak memory.",
            "Packing parity is scoped to the same chunk boundaries; shorter chunks reset available context.",
            "No trained checkpoint: one matched optimizer diagnostic update only.",
            "Val is data-only in this chapter; test is metadata/hash only.",
        ],
    }
    args.output_dir.mkdir(parents=True,exist_ok=True)
    target = args.output_dir/"ch18_report.json"
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                 sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(f"PASS deterministic CH18 experiment report sha256={sha256(target.read_bytes()).hexdigest()}",flush=True)


if __name__ == "__main__":
    main()
