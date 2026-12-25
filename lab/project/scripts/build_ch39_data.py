"""Freeze authored bilingual teaching fixtures before training; no tokenizer/model."""
import json
from hashlib import sha256
from pathlib import Path
from ar import ar  # Arabic data by its Latin name: project/src/ar.json
ROOT=Path(__file__).resolve().parents[1]
P="original-authored-ch39-educational-fixture-v1"
L="original teaching material for this educational project; no public license asserted"
DATA=ROOT/"data/ch39"; CONFIG=ROOT/"configs/capstone/ch39_data.json"
# A group stays together in one split. Each prompt pair is authored; no external corpus.
def tool(t, **args):
    return json.dumps({"v":1,"type":"call","tool":t,"args":args},separators=(",",":"))
# family,kind,Arabic prompt,English prompt,chosen,rejected,DPO subset
TRAIN=[
("sum-simple","arithmetic",ar("build_ch39_data_14"),"Find the sum of twelve and five.","17","16",True),
("subtract-simple","arithmetic",ar("build_ch39_data_15"),"Subtract four from nineteen.","15","14",True),
("multiply-simple","arithmetic",ar("build_ch39_data_16"),"Calculate six times four.","24","25",True),
("divide-simple","arithmetic",ar("build_ch39_data_17"),"Divide twenty-one by three.","7","6",True),
("square","arithmetic",ar("build_ch39_data_18"),"What is eight squared?","64","16",True),
("double","arithmetic",ar("build_ch39_data_19"),"Double the number thirteen.","26","27",False),
("sum-three","arithmetic",ar("build_ch39_data_20"),"Add two, three, and nine.","14","13",False),
("max-list","arithmetic",ar("build_ch39_data_21"),"Find the largest of 2, 6, and 1.","6","2",False),
("echo-code","format",ar("build_ch39_data_22"),"Copy code K3 verbatim without explanation.","K3","K4",True),
("upper-word","format",ar("build_ch39_data_23"),"Write the word cat in uppercase.","CAT","CATS",True),
("ordered-label","format",ar("build_ch39_data_24"),"Place B followed by R without a separator.","BR","RB",True),
("single-letter","format",ar("build_ch39_data_25"),"Write only the second character of XYZ.","Y","Z",True),
("lower-word","format",ar("build_ch39_data_26"),"Convert MAP to lowercase letters.","map","maps",True),
("prefix-code","format",ar("build_ch39_data_27"),"Append digit 4 to the letter T.","T4","4T",False),
("delimited-code","format",ar("build_ch39_data_28"),"Put the code ON inside square brackets.","[ON]","ON",False),
("box-label","context",ar("build_ch39_data_29"),"The first box is tagged M2 and the second P7. What is the second tag?","P7","M2",True),
("locker-id","context",ar("build_ch39_data_30"),"Adel has locker 8; Layla has locker 3. Which locker belongs to Adel?","8","3",True),
("route-name","context",ar("build_ch39_data_31"),"Bus C travels east and bus D travels west. Which bus heads west?","D","C",True),
("sample-label","context",ar("build_ch39_data_32"),"Sample N4 is liquid and J5 is solid. Select the liquid sample code.","N4","J5",True),
("receipt-count","context",ar("build_ch39_data_33"),"The receipt lists three books and five pens. How many pens?","5","3",True),
("office-floor","context",ar("build_ch39_data_34"),"Office R is on floor 2 and Q on floor 4. Which floor is Q on?","4","2",False),
("lamp-state","context",ar("build_ch39_data_35"),"Lamp A is off and B is on. Name the illuminated lamp by its code.","B","A",False),
("shelf-id","context",ar("build_ch39_data_36"),"The dictionary is on shelf H; the atlas is on W. Which shelf holds the dictionary?","H","W",False),
("add-request","tool",ar("build_ch39_data_37"),"Build an add tool call with operands 4 and 7.",tool("add",a=4,b=7),tool("mul",a=4,b=7),True),
("mul-request","tool",ar("build_ch39_data_38"),"Pass 3 and 8 to the mul tool.",tool("mul",a=3,b=8),tool("add",a=3,b=8),True),
("add-negative","tool",ar("build_ch39_data_39"),"Issue add with operands negative two and six.",tool("add",a=-2,b=6),tool("add",a=2,b=6),True),
("mul-zero","tool",ar("build_ch39_data_40"),"Construct mul with first operand zero and second nine.",tool("mul",a=0,b=9),tool("mul",a=9,b=9),True),
("lookup-red","tool",ar("build_ch39_data_41"),"Ask lookup to retrieve key red.",tool("lookup",key="red"),tool("lookup",key="blue"),True),
("mul-pair","tool",ar("build_ch39_data_42"),"Create a mul call assigning a=5 and b=11.",tool("mul",a=5,b=11),tool("mul",a=5,b=10),False),
("add-pair","tool",ar("build_ch39_data_43"),"Prepare the add request for a=13 and b=2.",tool("add",a=13,b=2),tool("add",a=12,b=2),False),
]
VAL=[
("min-list","arithmetic",ar("build_ch39_data_46"),"Identify the smallest of eight, four, and nine.","4","8",True),
("triple","arithmetic",ar("build_ch39_data_47"),"What is three times the quantity seven?","21","20",False),
("repeat-label","format",ar("build_ch39_data_48"),"Repeat letter Z twice without a space.","ZZ","Z",True),
("ticket-route","context",ar("build_ch39_data_49"),"Route X departs at 9 and route Y at 6. When does Y depart?","6","9",True),
("val-add-digits","tool",ar("build_ch39_data_50"),"Send sixteen then three to add.",tool("add",a=16,b=3),tool("add",a=15,b=3),True),
("val-lookup-blue","tool",ar("build_ch39_data_51"),"Form a lookup message for the key blue.",tool("lookup",key="blue"),tool("lookup",key="red"),False),
]
# Frozen test cases, not encoded by the training loader.
TEST=[
("remaining-items","arithmetic",ar("build_ch39_data_55"),"You have fourteen pieces and give a colleague five. How many remain?","9"),
("row-seats","arithmetic",ar("build_ch39_data_56"),"A hall has five rows of six chairs each. How many chairs?","30"),
("split-shares","arithmetic",ar("build_ch39_data_57"),"Share 32 sheets equally among four people. What is each person's share?","8"),
("last-symbol","format",ar("build_ch39_data_58"),"Extract only the last letter of LMN.","N"),
("format-dash","format",ar("build_ch39_data_59"),"Insert a hyphen between U and 2 with no spaces.","U-2"),
("reverse-symbols","format",ar("build_ch39_data_60"),"Write code VW in reverse, with nothing else.","WV"),
("weather-city","context",ar("build_ch39_data_61"),"Today's report: city G is rainy and city F sunny. Give the sunny city code.","F"),
("drawer-number","context",ar("build_ch39_data_62"),"Drawer 1 contains a key; drawer 7 contains a card. Which drawer holds the card?","7"),
("packet-destination","context",ar("build_ch39_data_63"),"Package K goes to the lab and package S to the library. Give the library package code.","S"),
("eval-add-negative","tool",ar("build_ch39_data_64"),"Build the add request with a=-3 and b=14.",tool("add",a=-3,b=14)),
("eval-mul-negative","tool",ar("build_ch39_data_65"),"Direct -4 and 2 to mul in JSON.",tool("mul",a=-4,b=2)),
("eval-mul-distinct","tool",ar("build_ch39_data_66"),"Return a mul envelope assigning the two operands twelve and six.",tool("mul",a=12,b=6)),
]
SYSTEM={
"ar":{"arithmetic":ar("build_ch39_data_69"),"format":ar("build_ch39_data_69_2"),"context":ar("build_ch39_data_69_3"),"tool":ar("build_ch39_data_69_4")},
"en":{"arithmetic":"Answer with an integer only.","format":"Write only the requested literal output.","context":"Use the supplied facts and write only the answer.","tool":"Only JSON: v=1, type=call, tool, args. add/mul take a,b; lookup takes key."}}
def pack(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
def to_bytes(rows):
    return "".join(map(pack,rows)).encode("utf-8")
def entries(split,rows):
    sft,pref,evaluation=[],[],[]
    for row in rows:
        family,kind,ar,en,chosen,*tail=row
        gid=f"ch39-{family}"
        for lang,user in [("ar",ar),("en",en)]:
            info={"id":f"{gid}-{lang}","group_id":gid,"language":lang,"provenance":P,"license":L}
            prompt=[{"role":"system","content":SYSTEM[lang][kind]},{"role":"user","content":user}]
            if split=="test":
                evaluation.append(dict(info,kind=kind,prompt=prompt,expected=chosen))
            else:
                rejected,include=tail
                sft.append(dict(info,messages=prompt+[{"role":"assistant","content":chosen}]))
                if include:
                    pref.append(dict(info,id=info["id"]+"-pref",prompt=prompt,chosen=chosen,rejected=rejected))
    return sft,pref,evaluation
def make():
    output={}
    for split,rows in [("train",TRAIN),("val",VAL),("test",TEST)]:
        s,p,e=entries(split,rows)
        if split=="test":
            output["eval.jsonl"]=to_bytes(e)
        else:
            output[f"sft_{split}.jsonl"]=to_bytes(s); output[f"preferences_{split}.jsonl"]=to_bytes(p)
    assert len(TRAIN)==30 and len(VAL)==6 and len(TEST)==12
    manifest={"format":"arabic_llm.ch39_manifest.v1",
              "scope":"authored bilingual fixtures locked before training; broad task types repeat but group-specific prompts disjoint",
              "counts":{"sft_train":60,"sft_val":12,"preferences_train":40,"preferences_val":8,"eval":24},
              "group_counts":{"train":30,"val":6,"test":12},
              "sha256":{name:sha256(raw).hexdigest() for name,raw in output.items()},
              "provenance":P,"license":L,
              "preference_overlap_policy":"DPO is an explicit subset of same-split SFT prompts; chosen equals target; no eval references",
              "blind_benchmark":False,"semantic_independence_proven":False}
    raw=pack(manifest).encode(); output["manifest.json"]=raw
    config={"chapter":39,"format":"arabic_llm.ch39_data.v1","manifest_path":"data/ch39/manifest.json",
            "manifest_sha256":sha256(raw).hexdigest(),"tokenizer_path":"artifacts/ch38/tokenizer.json",
            "tokenizer_sha256":"fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c",
            "pretrain_corpus_path":"data/ch38/corpus.jsonl","context_length":256,"vocab_size":1024,
            "evaluation_scope":"fixed test raw references; encode only evaluation path; no fitting"}
    config["pretrain_corpus_sha256"]=sha256((ROOT/config["pretrain_corpus_path"]).read_bytes()).hexdigest()
    return output,pack(config).encode()
if __name__=="__main__":
    output,raw=make(); DATA.mkdir(exist_ok=True)
    for path,blob in [(DATA/name,b) for name,b in output.items()]+[(CONFIG,raw)]:
        if path.exists():
            assert path.read_bytes()==blob,f"refusing overwrite: {path}"
        else:
            path.write_bytes(blob)
        print(path.relative_to(ROOT),sha256(blob).hexdigest())
