"""CH24 independent stdlib audit, no model execution.

Rebuilds rank-ordered byte merges, framing, spans, shifted/padded targets,
dataset fingerprints and raw checkpoint weight digest. Logit properties and
zero-update claims are checked as recorded evidence, not re-executed here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import unicodedata

from audit_ch22 import ROOT, canonical, load, parse, require, sha, verify_meta
from audit_ch23 import audit_checkpoint, independent_bpe
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

CONFIG_HASH = "278e72034ecb05bb4156b5d9a72b6ce4bf37770b84d0d775ac388d9e6f98bc0f"
SPLITS = ("train", "val", "test")
HEADERS = {r: "["+r+"]\n" for r in ("system", "user", "assistant")}
ROLE_ID = {"system":0, "user":1, "assistant":2}
KIND_ID = {"header":0, "content":1, "eos":2}
PAD, BOS, EOS, IGNORE = 256, 257, 258, -100
LIMIT, VOCAB = 128, 768


def eq(actual, expected, what):
    # Canonical JSON distinguishes true from 1 and 1.0 from integer 1.
    require(canonical(actual) == canonical(expected), f"{what}: mismatch")


def read_jsonl(path):
    text = path.read_bytes().decode("utf-8", errors="strict")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    require(lines and all(line.strip() for line in lines), "nonempty JSONL rows")
    return [parse(line) for line in lines]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def make_frames(messages, encode, prompt=False):
    require(type(messages) is list and bool(messages), "message list")
    seq, spans = [BOS], [{"start":0,"end":1,"role":None,"kind":"bos","message_index":None}]
    roles, kinds = [None], ["bos"]
    start = int(messages[0]["role"] == "system")
    alternation = ["user" if i%2==0 else "assistant" for i in range(len(messages)-start)]
    expected = (["system"] if start else []) + alternation
    require(bool(alternation), "user history required")
    eq([m["role"] for m in messages], expected, "role grammar")
    eq(expected[-1], "user" if prompt else "assistant", "terminal role")

    def add(ids, role, kind, idx):
        require(ids and all(type(i) is int and 0<=i<VOCAB for i in ids), "frame ID range")
        spans.append({"start":len(seq),"end":len(seq)+len(ids),"role":role,"kind":kind,
                      "message_index":idx})
        seq.extend(ids)
        roles.extend([role]*len(ids))
        kinds.extend([kind]*len(ids))

    for idx,message in enumerate(messages):
        require(set(message)=={"content","role"} and type(message["content"]) is str
                and bool(message["content"]), "message schema")
        role, content = message["role"], message["content"]
        header = encode(HEADERS[role].encode("utf-8"))
        body = encode(content.encode("utf-8",errors="strict"))
        require(not ({PAD,BOS,EOS}&set(header+body)), "special ID in ordinary text")
        add(header, role, "header", idx)
        add(body, role, "content", idx)
        add([EOS], role, "eos", idx)
    if prompt:
        add(encode(HEADERS["assistant"].encode("utf-8")), "assistant", "header", len(messages))
    require(len(seq)<=LIMIT, "context budget")
    eq(seq.count(BOS),1,"BOS count")
    eq(seq.count(EOS),len(messages),"EOS count")
    require(PAD not in seq, "padding inside framed chat")
    return seq, spans, roles, kinds


def validate_data(config, report):
    manifest_path=ROOT/config["instruction_manifest"]["path"]
    manifest=load(manifest_path)
    eq(manifest["format"], "arabic_llm.instruction_data", "dataset version")
    eq(manifest["version"], 1, "dataset version number")
    eq(manifest["context_budget"], LIMIT, "manifest context")
    eq(manifest["tokenizer_sha256"], config["tokenizer"]["sha256"], "manifest tokenizer")
    eq(manifest["split_ratio_percent"], {"train":70,"val":15,"test":15},"split ratio")
    # Lexical hashes of complete pretraining documents; no pretraining test
    # tokenization, scoring, or use in the instruction examples.
    pretrain_path=ROOT/"data/ch02/corpus.jsonl"
    pretrain=read_jsonl(pretrain_path)
    pre_ids={x["id"] for x in pretrain}
    pre_groups={x["group_id"] for x in pretrain}
    pre_hashes={sha(normalize(x["text"]).encode("utf-8")) for x in pretrain}
    records,fingerprints={},{}
    ids,convs,group_owner,members,request_owner=set(),set(),{},{},{}
    split_counts={}
    for split in SPLITS:
        info=manifest["files"][split]
        path=ROOT/f"data/ch24/{split}.jsonl"
        eq(info["path"], f"data/ch24/{split}.jsonl", "split path")
        eq(sha(path.read_bytes()), info["sha256"], "split raw digest")
        rows=read_jsonl(path)
        fingerprints[split]=sha(canonical(rows))
        eq(fingerprints[split], info["fingerprint"], "split content fingerprint")
        records[split]=rows
        groups,counts=set(),Counter()
        for rec in rows:
            require(set(rec)=={"id","group_id","language","messages","provenance","license"},
                    "record exact fields")
            for name in ("id","group_id","language","provenance","license"):
                s=rec[name]
                require(type(s) is str and bool(s) and s.strip()==s and
                        not any(unicodedata.category(c) in ("Cc","Cs") for c in s),
                        "record metadata field")
            require(rec["id"] not in ids and rec["id"] not in pre_ids,
                    "record ID collision")
            ids.add(rec["id"])
            group=rec["group_id"]
            require(group not in pre_groups and group_owner.setdefault(group,split)==split,
                    "group leakage")
            groups.add(group)
            language=rec["language"]
            require(language in ("ar","en"),"language class")
            members.setdefault(group,[]).append(language)
            counts[language]+=1
            convo=sha(canonical(rec["messages"]))
            require(convo not in convs,"duplicate conversation")
            convs.add(convo)
            for message in rec["messages"]:
                normalized=normalize(message["content"])
                require(normalized,"empty normalized content")
                content_hash=sha(normalized.encode("utf-8"))
                require(content_hash not in pre_hashes,"message equals complete pretraining document")
                if message["role"]=="user":
                    require(request_owner.setdefault(content_hash,split)==split,
                            "normalized user request split leak")
        split_counts[split]={"records":len(rows),"groups":len(groups),
                             "languages":dict(sorted(counts.items()))}
    require(all(sorted(v)==["ar","en"] for v in members.values()),"bilingual group integrity")
    eq([len(records[s]) for s in SPLITS],[28,6,6],"fixed dataset cardinality")
    observed={
        "records":len(ids),"groups":len(group_owner),"splits":split_counts,
        "group_assignments":dict(sorted(group_owner.items())),
        "unique_exact_conversations":len(convs),"unique_normalized_user_requests":len(request_owner),
        "pretrain_metadata_checked":True,"pretrain_corpus_sha256":sha(pretrain_path.read_bytes()),
        "exact_conversation_overlap":0,"cross_split_normalized_user_overlap":0,
        "cross_split_group_overlap":0,
    }
    eq(observed,manifest["validation"],"data validation summary")
    eq(fingerprints,report["split_fingerprints"],"reported split fingerprints")
    fp=sha(canonical({"manifest":sha(manifest_path.read_bytes()),"splits":fingerprints}))
    eq(fp,report["dataset_fingerprint"],"dataset fingerprint")
    return records,observed


def audit_template(directory,report,config,encode):
    path=directory/"ch24_chat_template.json"
    verify_meta(path,report["template"])
    template=load(path)
    tok=load(ROOT/config["tokenizer"]["path"])
    expected={"tokenizer_sha256":config["tokenizer"]["sha256"],"max_tokens":LIMIT,
        "template":{
            "format":"arabic_llm.chat_template","version":1,"vocab_size":VOCAB,
            "tokenizer_merges_sha256":sha(canonical(tok["merges"])),
            "special_ids":{"pad":PAD,"bos":BOS,"eos":EOS},
            "headers":{r:{"text":text,"ids":encode(text.encode("utf-8"))}
                       for r,text in HEADERS.items()},
            "framing":"bos_once; independent_bpe_header; independent_bpe_content; eos_per_completed_message; no_pad",
            "complete":"system? (user assistant)+",
            "prompt":"system? (user assistant)* user; append assistant header only",
            "canonical_decode":"strict_utf8_and_reencode_each_payload; exact_header_ids",
            "span_order":"absolute half-open [start,end); bos, header, content, eos",
            "max_tokens_includes_all_framing":True,
        }}
    eq(template,expected,"independent template manifest")
    return template


def audit_encodings(directory,records,report,encode):
    rebuilt={}
    metadata={}
    summaries={}
    for split in SPLITS:
        path=directory/f"ch24_{split}_encodings.jsonl"
        rs=[]
        role_counts=Counter()
        language_counts=Counter()
        multi=0
        for record in records[split]:
            seq,spans,roles,kinds=make_frames(record["messages"],encode)
            prompt,pspans,_,_=make_frames(record["messages"][:-1],encode,prompt=True)
            eq(seq[:len(prompt)],prompt,"prompt exact prefix")
            eq(spans[:len(pspans)],pspans,"prompt ownership prefix")
            candidate=[role=="assistant" and kind in ("content","eos")
                       for role,kind in zip(roles[1:],kinds[1:])]
            require(any(candidate),"nonempty candidate targets")
            rs.append({
                "id":record["id"],"group_id":record["group_id"],"language":record["language"],
                "ids":seq,"spans":spans,"prompt_ids":prompt,"prompt_spans":pspans,
                "assistant_candidate_mask":candidate,"targets":len(seq)-1,
                "assistant_candidate_targets":sum(candidate),
            })
            metadata[record["id"]]=(seq,roles,kinds)
            role_counts.update(m["role"] for m in record["messages"])
            language_counts.update([record["language"]])
            multi+=sum(m["role"]=="assistant" for m in record["messages"])>1
        eq(read_jsonl(path),rs,"all independently rebuilt encodings")
        require(path.read_bytes()==b"".join(canonical(row)+b"\n" for row in rs),
                "canonical encoding bytes")
        verify_meta(path,report["splits"][split]["encoding_artifact"])
        total=sum(x["targets"] for x in rs)
        selected=sum(x["assistant_candidate_targets"] for x in rs)
        lengths=[len(x["ids"]) for x in rs]
        summary={
            "records":len(rs),"groups":len({r["group_id"] for r in records[split]}),
            "languages":dict(sorted(language_counts.items())),
            "message_roles":dict(sorted(role_counts.items())),"multi_turn_records":multi,
            "tokens_including_bos":sum(lengths),"min_sequence_tokens":min(lengths),
            "max_sequence_tokens":max(lengths),"next_token_targets":total,
            "assistant_candidate_targets":selected,"other_targets":total-selected,
            "roundtrip_complete":len(rs),"roundtrip_prompt":len(rs),
        }
        eq(summary,{k:v for k,v in report["splits"][split].items() if k!="encoding_artifact"},
           "encoded split totals")
        rebuilt[split]=rs
        summaries[split]=summary
    return rebuilt,metadata,summaries


def audit_probe(report,config,records,metadata,checkpoint):
    probe=report["model_probe"]
    expected_ids=[next(r["id"] for r in records["train"] if r["language"]==language)
                  for language in ("ar","en")]
    eq(probe["split"],"train","probe split")
    eq(probe["record_ids"],expected_ids,"deterministic train-only probe IDs")
    lengths=[len(metadata[i][0])-1 for i in expected_ids]
    t=max(lengths)
    expected={k:[] for k in ("input_ids","target_ids","valid_mask","target_role_ids",
                             "target_kind_ids","assistant_candidate_mask","segment_ids","position_ids")}
    for ident,n in zip(expected_ids,lengths):
        seq,roles,kinds=metadata[ident]
        pad=t-n
        expected["input_ids"].append(seq[:-1]+[PAD]*pad)
        expected["target_ids"].append(seq[1:]+[IGNORE]*pad)
        expected["valid_mask"].append([True]*n+[False]*pad)
        expected["target_role_ids"].append([ROLE_ID[r] for r in roles[1:]]+[-1]*pad)
        expected["target_kind_ids"].append([KIND_ID[k] for k in kinds[1:]]+[-1]*pad)
        expected["assistant_candidate_mask"].append(
            [r=="assistant" and k in ("content","eos") for r,k in zip(roles[1:],kinds[1:])]
            +[False]*pad)
        expected["segment_ids"].append([0]*n+[-1]*pad)
        expected["position_ids"].append(list(range(n))+[-1]*pad)
    expected["lengths"]=lengths
    for key,val in expected.items():
        eq(probe[key],val,"probe "+key)
    valid=sum(lengths)
    candidates=sum(sum(row) for row in expected["assistant_candidate_mask"])
    eq(probe["valid_targets"],valid,"probe valid targets")
    eq(probe["assistant_candidate_targets"],candidates,"probe candidate targets")
    eq(probe["logits_shape"],[len(lengths),t,VOCAB],"recorded logits shape")
    eq(probe["logits_finite"],True,"recorded finite claim")
    errors=probe["batch_vs_single_max_abs"]
    require(type(errors) is list and len(errors)==len(lengths)
            and all(type(e) in (int,float) and math.isfinite(e) and 0<=e<=1e-5 for e in errors),
            "recorded batch/single parity tolerance")
    eq(probe["base_checkpoint_sha256"],config["base_checkpoint"]["sha256"],"probe checkpoint")
    for key in ("base_model_sha256_before","base_model_sha256_after"):
        eq(probe[key],checkpoint["model_sha256"],"recorded probe weight digest "+key)
    eq(probe["weights_unchanged"],True,"recorded unchanged weights")
    eq(probe["optimizer_updates"],0,"recorded optimizer updates")
    eq(probe["backward_calls"],0,"recorded backward calls")
    eq(probe["model_forward_calls"],3,"recorded forward count")
    return {"records":expected_ids,"shape":[len(lengths),t,VOCAB],"lengths":lengths,
            "valid_targets":valid,"assistant_candidates":candidates,
            "recorded_max_abs":max(errors),"recorded_optimizer_updates":0}


def audit_injection(report,encode):
    messages=[{"role":"user","content":ar("audit_ch24_284")},
              {"role":"assistant","content":ar("audit_ch24_285")}]
    seq,spans,roles,kinds=make_frames(messages,encode)
    eq(report["injection_probe"]["messages"],messages,"literal header probe messages")
    eq(report["injection_probe"]["ids"],seq,"literal header probe IDs")
    eq(report["injection_probe"]["spans"],spans,"literal header probe spans")
    eq(report["injection_probe"]["eos_count"],seq.count(EOS),"literal header probe EOS")
    eq(report["injection_probe"]["roundtrip"],True,"recorded literal probe roundtrip")
    require(seq.count(EOS)==2 and all(
        roles[i]=="user" and kinds[i]=="content"
        for s in spans if s["role"]=="user" and s["kind"]=="content"
        for i in range(s["start"],s["end"])),"literal text stays user payload")
    return {"eos_count":2,"user_payload_contains_literal_role_strings":True}


def audit(directory):
    config_path=ROOT/"configs/data/ch24.json"
    eq(sha(config_path.read_bytes()),CONFIG_HASH,"frozen CH24 config")
    config=load(config_path)
    for k,v in (("chapter",24),("version",1),("vocab_size",VOCAB),("max_tokens",LIMIT),
                ("bos_id",BOS),("eos_id",EOS),("pad_id",PAD)):
        eq(config[k],v,"config "+k)
    report_path=directory/"ch24_report.json"
    report=load(report_path)
    eq(report["chapter"],24,"chapter report")
    eq(report["status"],"PASS","report result")
    eq(report["config_sha256"],CONFIG_HASH,"report config hash")
    eq(report["config"],config,"report config")
    for key in ("tokenizer","instruction_manifest","base_checkpoint","base_training_report"):
        ref=config[key]
        eq(sha((ROOT/ref["path"]).read_bytes()),ref["sha256"],"artifact binding "+key)
    base=load(ROOT/config["base_training_report"]["path"])
    checkpoint=audit_checkpoint(ROOT/config["base_checkpoint"]["path"],base)
    encode=independent_bpe()
    template=audit_template(directory,report,config,encode)
    records,data_validation=validate_data(config,report)
    rows,metadata,summaries=audit_encodings(directory,records,report,encode)
    probe=audit_probe(report,config,records,metadata,checkpoint)
    literal=audit_injection(report,encode)
    eq(report["environment"]["device"],"cpu","recorded device")
    eq(report["environment"]["precision"],"fp32","recorded precision")
    return {"status":"PASS","chapter":24,"source_report_sha256":sha(report_path.read_bytes()),
            "config_sha256":CONFIG_HASH,
            "tokenizer_sha256":config["tokenizer"]["sha256"],
            "dataset_fingerprint":report["dataset_fingerprint"],
            "validated_records":sum(len(x) for x in rows.values()),
            "independent_split_summaries":summaries,"independent_data_validation":data_validation,
            "independent_header_ids":{r:data["ids"] for r,data in template["template"]["headers"].items()},
            "base_checkpoint":checkpoint,"reconstructed_probe":probe,
            "literal_header_probe":literal,"model_executed_by_auditor":False,
            "scope":[
                "Independently rebuilds all 40 full and prompt token sequences, spans and candidate targets.",
                "Receives frozen tokenizer and source-record bytes; checks exact lexical/group separation and file fingerprints.",
                "Independently opens raw CH23 checkpoint and computes model-weight fingerprint; all target batch tensors reconstructed.",
                "The report's logit shape, finite flag, single/batched parity, forward/backward/update counts and unchanged-weight digest are checked as recorded evidence only; no model execution by this auditor.",
                "No proof of semantic prompt-injection resistance or guaranteed semantic data isolation."
            ]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.artifacts)
    path=args.output or args.artifacts/"ch24_independent_audit.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                    encoding="utf-8")
    print("PASS independent CH24 audit: 40 conversations + prompts; shifted mask totals; disjoint groups; raw CH23 checkpoint; train-only batch metadata")
    print("SHA-256",sha(path.read_bytes()))


if __name__=="__main__":
    main()
