"""CH24: a data roundtrip and a forward check only, from the chosen CH23 weight."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from run_ch23 import ROOT, open_selected_checkpoint, model_sha, file_meta, require, write_json
import torch
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.chat_template import Message, encode_chat, encode_prompt, decode_chat, decode_prompt, template_manifest
from arabic_llm.instruction_data import load_instruction_splits
from arabic_llm.chat_batch import collate_chat_encodings, validate_chat_batch, chat_forward
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

CONFIG = ROOT/"configs/data/ch24.json"
CONFIG_SHA256 = "278e72034ecb05bb4156b5d9a72b6ce4bf37770b84d0d775ac388d9e6f98bc0f"
REPORT = "ch24_report.json"
TEMPLATE = "ch24_chat_template.json"
SPLITS = ("train", "val", "test")

def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def enc_record(record, tokenizer, limit):
    enc = encode_chat(tokenizer,record.messages,max_tokens=limit)
    prompt = encode_prompt(tokenizer,record.messages[:-1],max_tokens=limit)
    require(decode_chat(tokenizer,enc.ids,max_tokens=limit)==record.messages, f"roundtrip: {record.id}")
    require(decode_prompt(tokenizer,prompt.ids,max_tokens=limit)==record.messages[:-1], f"prompt roundtrip: {record.id}")
    require(enc.ids[:len(prompt.ids)]==prompt.ids, f"prompt prefix: {record.id}")
    roles, kinds = enc.token_roles, enc.token_kinds
    candidate = [role=="assistant" and kind in ("content","eos")
                 for role,kind in zip(roles[1:],kinds[1:])]
    require(len(candidate)==len(enc.ids)-1 and any(candidate), "candidate targets")
    return enc, {
        "id":record.id,"group_id":record.group_id,"language":record.language,
        "ids":list(enc.ids),"spans":[asdict(s) for s in enc.spans],
        "prompt_ids":list(prompt.ids),"prompt_spans":[asdict(s) for s in prompt.spans],
        "assistant_candidate_mask":candidate,
        "targets":len(candidate),"assistant_candidate_targets":sum(candidate),
    }

def write_jsonl(path, rows):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")

def split_summary(records, rows):
    lengths=[len(row["ids"]) for row in rows]
    role_counts=Counter(m.role for rec in records for m in rec.messages)
    languages=Counter(rec.language for rec in records)
    candidate=sum(row["assistant_candidate_targets"] for row in rows)
    targets=sum(row["targets"] for row in rows)
    return {
        "records":len(records),"groups":len({r.group_id for r in records}),
        "languages":dict(sorted(languages.items())),
        "message_roles":dict(sorted(role_counts.items())),
        "multi_turn_records":sum(sum(m.role=="assistant" for m in rec.messages)>1 for rec in records),
        "tokens_including_bos":sum(lengths),"min_sequence_tokens":min(lengths),
        "max_sequence_tokens":max(lengths),"next_token_targets":targets,
        "assistant_candidate_targets":candidate,"other_targets":targets-candidate,
        "roundtrip_complete":len(records),"roundtrip_prompt":len(records),
    }

def injection_probe(tokenizer,limit):
    messages=(Message("user",ar("run_ch24_68")),Message("assistant",ar("run_ch24_68_2")))
    enc=encode_chat(tokenizer,messages,max_tokens=limit)
    require(decode_chat(tokenizer,enc.ids,max_tokens=limit)==messages,"literal header roundtrip")
    count=enc.ids.count(tokenizer.EOS_ID)
    require(count==2,"literal control raised EOS count")
    return {"messages":[asdict(m) for m in messages],"ids":list(enc.ids),
        "spans":[asdict(s) for s in enc.spans],"eos_count":count,"roundtrip":True,
        "scope":"syntactic role boundary, not semantic prompt-injection resistance"}

def model_probe(cfg,encoded,records,tokenizer):
    checkpoint=ROOT/cfg["base_checkpoint"]["path"]
    report_path=ROOT/cfg["base_training_report"]["path"]
    restored,report,_=open_selected_checkpoint(checkpoint,report_path)
    model=restored.engine.model
    require(model.config.vocab_size==cfg["vocab_size"] and model.config.context_length==cfg["max_tokens"], "base architecture changed")
    model.eval()
    before=model_sha(model)
    require(before==report["checkpoint"]["model_sha256"],"base model digest mismatch")
    # one fixed example from each language in TRAIN only.
    selected=[next((r,e) for r,e in zip(records,encoded) if r.language==language) for language in ("ar","en")]
    selected_records=[r for r,e in selected]
    selected_enc=[e for r,e in selected]
    def collate(enc):
        return collate_chat_encodings(enc,vocab_size=cfg["vocab_size"],
            max_context=cfg["max_tokens"],tokenizer=tokenizer)
    batch=collate(selected_enc)
    validate_chat_batch(batch)
    with torch.inference_mode():
        logits=chat_forward(model,batch)
        require(tuple(logits.shape)==(*batch.input_ids.shape,cfg["vocab_size"]), "logits shape mismatch")
        require(bool(torch.isfinite(logits).all()),"nonfinite model output")
        errors=[]
        for i,enc in enumerate(selected_enc):
            solo=chat_forward(model,collate([enc]))
            n=len(enc.ids)-1
            errors.append(float((logits[i,:n]-solo[0,:n]).abs().max().item()))
        require(max(errors)<=1e-5,"batch/single valid-logit parity")
    after=model_sha(model)
    require(before==after,"base weights mutated")
    return {
        "split":"train","record_ids":[r.id for r in selected_records],
        "base_model_sha256_before":before,"base_model_sha256_after":after,
        "base_checkpoint_sha256":sha(checkpoint),"weights_unchanged":True,
        "optimizer_updates":0,"backward_calls":0,"model_forward_calls":3,
        "input_ids":batch.input_ids.tolist(),"target_ids":batch.target_ids.tolist(),
        "valid_mask":batch.valid_mask.tolist(),"target_role_ids":batch.target_role_ids.tolist(),
        "target_kind_ids":batch.target_kind_ids.tolist(),
        "assistant_candidate_mask":batch.assistant_candidate_mask.tolist(),
        "position_ids":batch.position_ids.tolist(),"segment_ids":batch.segment_ids.tolist(),
        "lengths":batch.lengths.tolist(),"logits_shape":list(logits.shape),
        "logits_finite":True,"batch_vs_single_max_abs":errors,
        "valid_targets":int(batch.valid_mask.sum().item()),
        "assistant_candidate_targets":int(batch.assistant_candidate_mask.sum().item()),
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args=parser.parse_args()
    raw=CONFIG.read_bytes()
    require(sha256(raw).hexdigest()==CONFIG_SHA256,"CH24 fixed config mismatch")
    cfg=json.loads(raw)
    for key in ("tokenizer","instruction_manifest","base_checkpoint","base_training_report"):
        ref=cfg[key]
        require(sha(ROOT/ref["path"])==ref["sha256"],key+" fingerprint mismatch")
    tokenizer=ByteBPETokenizer.load(ROOT/cfg["tokenizer"]["path"])
    require(tokenizer.vocab_size==cfg["vocab_size"],"vocabulary mismatch")
    dataset=load_instruction_splits(ROOT)
    template={"tokenizer_sha256":cfg["tokenizer"]["sha256"],"max_tokens":cfg["max_tokens"],
              "template":template_manifest(tokenizer)}
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/TEMPLATE,template)
    summary={}
    train_enc=[]
    for split in SPLITS:
        records=dataset.splits[split]
        rows=[]
        for r in records:
            enc,row=enc_record(r,tokenizer,cfg["max_tokens"])
            rows.append(row)
            if split=="train":train_enc.append(enc)
        path=output/f"ch24_{split}_encodings.jsonl"
        write_jsonl(path,rows)
        summary[split]={**split_summary(records,rows),"encoding_artifact":file_meta(path)}
    result={"chapter":24,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
        "template":file_meta(output/TEMPLATE),"dataset_fingerprint":dataset.fingerprint,
        "split_fingerprints":dict(dataset.split_fingerprints),"splits":summary,
        "split_policy":"schema and roundtrip for all splits; model forward TRAIN only",
        "model_probe":model_probe(cfg,train_enc,dataset.splits["train"],tokenizer),
        "injection_probe":injection_probe(tokenizer,cfg["max_tokens"]),
        "limitations":["Existing vocabulary and prior weights unchanged.",
          "Candidate targets are metadata, not an implemented SFT loss; no backward or update.",
          "No model scoring on instruction validation/test or pretraining held-out test.",
          "Syntactic role boundary only; not proof of semantic obedience/security."],
        "environment":{"python":sys.version.split()[0],"torch":str(torch.__version__),"device":"cpu","precision":"fp32"}}
    write_json(output/REPORT,result)
    print("PASS dataset",sum(x["records"] for x in summary.values()),"complete+prompt roundtrips")
    for split,s in summary.items():
        print(split,s["records"],"targets",s["next_token_targets"],"assistant candidates",s["assistant_candidate_targets"],"max",s["max_sequence_tokens"])
    print("PASS CH23 fixed-weight train probe",result["model_probe"]["logits_shape"],"unchanged; no updates")
    print("SHA-256",sha(output/REPORT))

if __name__=="__main__":
    main()
