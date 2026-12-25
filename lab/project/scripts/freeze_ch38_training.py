"""Fix the CH38 plan before building the model; it depends only on the corpus sizes and synthetic measurements."""
from __future__ import annotations
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import math
from arabic_llm.ch38_data import prepare_ch38_data
from arabic_llm.ch38_train import ROOT, FORMAT, ARCH, OPTIMIZER, PILOTS, CONFIG_PATH
from arabic_llm.packed_data import build_packed_dataset, make_packed_loader

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def freeze(root: Path) -> dict:
    root=Path(root)
    dest=root/CONFIG_PATH
    if dest.exists():
        raise FileExistsError(str(dest))
    with TemporaryDirectory(prefix="ch38_freeze_data_") as temp:
        prepared=prepare_ch38_data(Path(temp), root=root)
        b={"context_length":256,"chunk_length":256,"pack":True}
        train,val=(build_packed_dataset(prepared.frozen_data, split, **b)
                   for split in ("train","val"))
        # the number of windows is fixed here: max_slots=B*T, max_batch_size=B; a row does not exceed T.
        loader=make_packed_loader(train,max_slots=512,max_batch_size=2,seed=3802,
                                  epoch=0,shuffle=True,num_workers=0)
        windows_per_epoch=math.ceil(len(loader)/2)
        # set a budget of at least 160 updates, 12 epochs at the least, and 24 at the most.
        # this rule does not depend on val NLL or on the model's outputs.
        epochs=min(24,max(12,math.ceil(160/windows_per_epoch)))
        planned_updates=epochs*windows_per_epoch
        training={"seed":3801,"data_order_seed":3802,"epochs":epochs,"batch_size":2,
                  "accumulation_steps":2,"peak_lr":.001,"min_lr":.0001,
                  "warmup_steps":max(1,math.ceil(.05*planned_updates)),
                  "max_grad_norm":1.,"precision":"fp32","resume_after_epoch":epochs//2}
        cfg={"format":FORMAT,"chapter":38,"version":1,"device":"cpu","threads":1,
             "scope":"bounded educational CPU pretraining; not training reference 15.7M profile",
             "prepared_config_sha256":prepared.config_sha256,
             "data_manifest_sha256":digest(prepared.manifest_path),
             "architecture":ARCH,"optimizer":OPTIMIZER,"batching":b,"training":training,
             "selection":"terminal epoch only; validation for description, not selection",
             "budget":{"train_targets_per_epoch":train.target_count,
                       "val_targets_per_pass":val.target_count,"train_rows":len(train),
                       "val_rows":len(val),"planned_updates":planned_updates,
                       "planned_seen_targets":epochs*train.target_count,
                       "unique_train_target_positions":train.target_count},
             "budget_rule":"min(24,max(12,ceil(160/windows_per_epoch))); no loss inspected",
             "pilot_sha256":{name:digest(root/"artifacts/ch38"/name) for name in PILOTS}}
        with dest.open("x",encoding="utf-8") as f:
            json.dump(cfg,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
            f.write("\n")
        return cfg

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    print(json.dumps(freeze(a.root),indent=2,sort_keys=True))
