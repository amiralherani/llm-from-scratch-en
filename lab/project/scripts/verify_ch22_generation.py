"""A second check of generation: copying the raw weights, without the generation interface."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import zipfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.tokenizer import ByteBPETokenizer

@torch.inference_mode()
def oracle(model, tokenizer, prompt, max_new=16):
    ids = tokenizer.encode(prompt, add_bos=True)
    out = []
    for _ in range(min(max_new, model.config.context_length-len(ids))):
        x = torch.tensor([ids], dtype=torch.long)
        z = model(x, segment_ids=torch.zeros_like(x),
                  position_ids=torch.arange(x.shape[1])[None, :],
                  valid_mask=torch.ones_like(x, dtype=torch.bool))
        assert tuple(z.shape)==(1,len(ids),tokenizer.vocab_size)
        row = z[0,-1].tolist()
        allowed = set(range(len(row)))-{tokenizer.PAD_ID,tokenizer.BOS_ID}
        token = max(allowed,key=lambda i:(row[i],-i))
        ids.append(token)
        out.append(token)
        if token == tokenizer.EOS_ID:
            break
    return out

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tokpath = ROOT/"artifacts/tokenizer_ch02.json"
    tokenizer = ByteBPETokenizer.load(tokpath)
    config = load_model_config(ROOT/"configs/model/tiny_frozen.json", tokenizer_path=tokpath)
    model = PackedDecoderLM(config, seed=0, device="cpu", dtype=torch.float32, backend="sdpa_math")
    tensors = {}
    with zipfile.ZipFile(ROOT/"artifacts/ch22_pretrained.ckpt") as z:
        manifest = json.loads(z.read("manifest.json"))
        for d in manifest["tensors"]:
            if d["name"].startswith("model/"):
                raw = z.read(d["member"])
                if sha256(raw).hexdigest()!=d["sha256"] or d["dtype"]!="float32":
                    raise RuntimeError("bad model tensor")
                tensors[d["name"][6:]] = torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(d["shape"]).clone()
    model.load_state_dict(tensors, strict=True)
    model.eval()
    evidence = json.loads((ROOT/"artifacts/ch22_generations.json").read_bytes())
    records = []
    for r in evidence["after_loaded_checkpoint"]:
        if r["mode"]!="greedy":
            continue
        out = oracle(model, tokenizer, r["prompt"])
        if out!=r["generated_ids"]:
            raise RuntimeError("manual token oracle mismatch")
        records.append({"language":r["language"],"generated_ids":out,"exact":True})
    if len(records)!=2:
        raise RuntimeError("missing oracle records")
    (ROOT/"artifacts/ch22_generation_oracle.json").write_text(json.dumps(
        {"status":"PASS","model_tensors":len(tensors),"records":records,
        "method":"raw float32 model-state copy; Python greedy argmax; no generate_packed or load_training_checkpoint"},
        indent=2,sort_keys=True)+"\n")
    print("PASS manual greedy oracle, 2 prompts, 20 raw model tensors")
if __name__=="__main__":
    main()
