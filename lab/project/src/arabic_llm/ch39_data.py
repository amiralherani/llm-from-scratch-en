"""CH39: frozen grouped bilingual instruction, preference and reserved tasks.
The loader only checks bytes, metadata, lexical collisions and role boundaries.
No BPE fit, tokenization, model forwarding or test scoring occurs here.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping, Sequence
import re
from .chat_template import Message, validate_messages
from .instruction_data import InstructionRecord, _strict_json, _field_text, normalize_request
from .preference_data import PreferenceRecord

ROOT=Path(__file__).resolve().parents[2]
CONFIG_SHA256="74737fd961057846db51dd96aecda551f211b16fd038f26ce6562f218c6488ee"
CONFIG="configs/capstone/ch39_data.json"
P="original-authored-ch39-educational-fixture-v1"
L="original teaching material for this educational project; no public license asserted"
KINDS=("arithmetic","format","context","tool")
FILENAMES=("sft_train.jsonl","sft_val.jsonl","preferences_train.jsonl","preferences_val.jsonl","eval.jsonl")
COUNTS={"sft_train":60,"sft_val":12,"preferences_train":40,"preferences_val":8,"eval":24}

def digest(raw:bytes)->str:
    return sha256(raw).hexdigest()

def read_verified(path:Path, expected:str)->bytes:
    raw=path.read_bytes()
    if digest(raw)!=expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return raw

def validate_common(row, *, pref=False)->None:
    for name in ("id","group_id","language","provenance","license"):
        _field_text(getattr(row,name),name)
    if row.language not in ("ar","en") or not re.fullmatch(r"ch39-[a-z0-9-]+",row.group_id):
        raise ValueError("invalid CH39 group or language")
    if row.id!=row.group_id+"-"+row.language+("-pref" if pref else ""):
        raise ValueError("invalid CH39 record ID")
    if row.provenance!=P or row.license!=L:
        raise ValueError("invalid provenance")

@dataclass(frozen=True)
class EvalTask:
    id:str
    group_id:str
    language:str
    kind:str
    prompt:tuple[Message,...]
    expected:str
    provenance:str
    license:str

    def __post_init__(self)->None:
        validate_common(self)
        _field_text(self.kind,"kind")
        _field_text(self.expected,"expected")
        if self.kind not in KINDS:
            raise ValueError("unknown evaluation task kind")
        if type(self.prompt) is not tuple or tuple(x.role for x in self.prompt)!=("system","user"):
            raise ValueError("evaluation must have system then user")
        validate_messages(self.prompt, mode="prompt")
        if self.kind=="arithmetic" and not re.fullmatch(r"(?:0|-?[1-9][0-9]*)",self.expected):
            raise ValueError("noncanonical integer expected")
        if self.kind=="tool":
            # Validate JSON envelope, never execute here.
            from .tool_runtime import parse_envelope, Call
            action=parse_envelope(self.expected)
            if not isinstance(action,Call):
                raise ValueError("expected tool call")
        if self.kind in ("format","context") and (not self.expected.isascii() or len(self.expected)>16):
            raise ValueError("expected short ASCII exact literal")

    @property
    def messages(self)->tuple[Message,...]:
        return self.prompt

    @property
    def category(self)->str:
        return self.kind

    def to_dict(self)->dict:
        return {"id":self.id,"group_id":self.group_id,"language":self.language,
                "kind":self.kind,"expected":self.expected,
                "prompt":[{"role":m.role,"content":m.content} for m in self.prompt],
                "provenance":self.provenance,"license":self.license}

    @classmethod
    def from_dict(cls,obj:object)->EvalTask:
        expected={"id","group_id","language","kind","prompt","expected","provenance","license"}
        if type(obj) is not dict or set(obj)!=expected or type(obj["prompt"]) is not list:
            raise ValueError("invalid evaluation schema")
        if any(type(m) is not dict or set(m)!={"role","content"} for m in obj["prompt"]):
            raise ValueError("invalid message schema")
        row=dict(obj); row["prompt"]=tuple(Message(**m) for m in obj["prompt"])
        return cls(**row)

def parse_rows(raw:bytes,record_type)->tuple:
    text=raw.decode("utf-8",errors="strict")
    if not text.endswith("\n"):
        raise ValueError("missing terminal newline")
    lines=text[:-1].split("\n")
    if any(not line.strip() for line in lines):
        raise ValueError("blank JSONL row")
    return tuple(record_type.from_dict(_strict_json(line)) for line in lines)

@dataclass(frozen=True)
class CH39Data:
    sft:Mapping[str,tuple[InstructionRecord,...]]
    preferences:Mapping[str,tuple[PreferenceRecord,...]]
    evaluation:tuple[EvalTask,...]
    config_sha256:str
    manifest_sha256:str
    tokenizer_path:Path
    tokenizer_sha256:str
    audit:dict

def validate_groups(sft: Mapping, preferences: Mapping, evaluation: Sequence, pretrain: set[str])->dict:
    """DPO reuses a subset of same-split SFT prompts intentionally; test does not."""
    if set(sft)!= {"train","val"} or set(preferences)!= {"train","val"}:
        raise ValueError("expected train/val only")
    owners={}; ids=set(); members=defaultdict(list); users=set()
    def register(row,split,prompt):
        validate_common(row)
        if row.id in ids or owners.setdefault(row.group_id,split)!=split:
            raise ValueError("duplicate ID or split group collision")
        ids.add(row.id); members[row.group_id].append(row.language)
        user=normalize_request(prompt[-1].content)
        if user in users or user in pretrain:
            raise ValueError("duplicate user or whole CH38 paragraph overlap")
        users.add(user)
        for m in prompt:
            if normalize_request(m.content) in pretrain:
                raise ValueError("whole CH38 paragraph overlap")
    for split,rows in sft.items():
        for row in rows:
            if tuple(m.role for m in row.messages)!=("system","user","assistant"):
                raise ValueError("expected one complete assistant target")
            register(row,split,row.messages[:-1])
            if normalize_request(row.messages[-1].content) in pretrain:
                raise ValueError("whole CH38 paragraph overlap")
    for row in evaluation:
        register(row,"test",row.prompt)
        if normalize_request(row.expected) in pretrain:
            raise ValueError("whole CH38 paragraph overlap")
    if any(sorted(langs)!=["ar","en"] for langs in members.values()):
        raise ValueError("group must contain one Arabic and one English member")
    pref_ids=set()
    for split,rows in preferences.items():
        sft_by_id={r.id:r for r in sft[split]}
        for row in rows:
            validate_common(row,pref=True)
            if row.id in pref_ids or row.id in ids or owners.get(row.group_id)!=split:
                raise ValueError("preference ID/group collision")
            pref_ids.add(row.id)
            base=sft_by_id.get(row.id.removesuffix("-pref"))
            if base is None or base.messages[:-1]!=row.prompt or base.messages[-1].content!=row.chosen:
                raise ValueError("preference must be same-split SFT subset")
            if normalize_request(row.rejected) in pretrain:
                raise ValueError("whole CH38 paragraph overlap")
        by_group=defaultdict(list)
        for row in rows:
            by_group[row.group_id].append(row.language)
        if any(sorted(langs)!=["ar","en"] for langs in by_group.values()):
            raise ValueError("preference group should be bilingual")
    observed={f"sft_{s}":len(v) for s,v in sft.items()}
    observed.update({f"preferences_{s}":len(v) for s,v in preferences.items()})
    observed["eval"]=len(evaluation)
    if observed!=COUNTS or Counter(owners.values())!={"train":30,"val":6,"test":12}:
        raise ValueError("unexpected counts")
    if Counter(r.kind for r in evaluation)!={k:6 for k in KINDS}:
        raise ValueError("evaluation kind imbalance")
    return {"counts":observed,"unique_group_ids":len(owners),"unique_primary_user_prompts":len(users),
            "group_counts":dict(Counter(owners.values())),"dpo_same_split_sft_subset":True,
            "cross_split_group_overlap":0,"cross_split_normalized_user_overlap":0,
            "whole_ch38_normalized_paragraph_overlap":0,"semantic_independence_proven":False,
            "test_encoded":0,"test_model_forwards":0,"tokenizer_fitted":False,
            "eval_kind_counts":dict(Counter(r.kind for r in evaluation))}

def load_ch39_data(root:Path|str=ROOT)->CH39Data:
    root=Path(root)
    cfg_raw=read_verified(root/CONFIG,CONFIG_SHA256); cfg=_strict_json(cfg_raw.decode())
    if cfg["chapter"]!=39 or cfg["format"]!="arabic_llm.ch39_data.v1":
        raise ValueError("invalid data contract")
    manifest_raw=read_verified(root/cfg["manifest_path"],cfg["manifest_sha256"])
    manifest=_strict_json(manifest_raw.decode())
    if manifest["format"]!="arabic_llm.ch39_manifest.v1" or manifest["counts"]!=COUNTS or set(manifest["sha256"])!=set(FILENAMES):
        raise ValueError("invalid data manifest")
    payload={name:read_verified(root/"data/ch39"/name,manifest["sha256"][name]) for name in FILENAMES}
    sft={s:parse_rows(payload[f"sft_{s}.jsonl"],InstructionRecord) for s in ("train","val")}
    pref={s:parse_rows(payload[f"preferences_{s}.jsonl"],PreferenceRecord) for s in ("train","val")}
    ev=parse_rows(payload["eval.jsonl"],EvalTask)
    pre=read_verified(root/cfg["pretrain_corpus_path"],cfg["pretrain_corpus_sha256"])
    pretext={normalize_request(_strict_json(line)["text"]) for line in pre.decode().splitlines()}
    audit=validate_groups(sft,pref,ev,pretext)
    tok=root/cfg["tokenizer_path"]
    read_verified(tok,cfg["tokenizer_sha256"])
    return CH39Data(MappingProxyType(sft),MappingProxyType(pref),ev,digest(cfg_raw),digest(manifest_raw),tok,cfg["tokenizer_sha256"],audit)
