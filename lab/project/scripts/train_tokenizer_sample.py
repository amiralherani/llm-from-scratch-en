"""Trains on train only, and measures the round trip on all the splits."""
import json
from pathlib import Path
from arabic_llm import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sample"

def read_split(name):
    records = [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if any(not isinstance(r.get("id"), str) or not isinstance(r.get("text"), str) for r in records):
        raise ValueError(f"invalid {name} record")
    return records

def main():
    splits = {name: read_split(name) for name in ("train", "val", "test")}
    ids = [r["id"] for records in splits.values() for r in records]
    texts = [r["text"] for records in splits.values() for r in records]
    assert len(ids) == len(set(ids)) and len(texts) == len(set(texts))
    tokenizer = ByteBPETokenizer().fit(
        [r["text"] for r in splits["train"]], vocab_size=512
    )
    save_path = ROOT / "artifacts" / "tokenizer_sample.json"
    save_path.parent.mkdir(exist_ok=True)
    tokenizer.save(save_path)
    tokenizer = ByteBPETokenizer.load(save_path)
    print(f"target_vocab=512, actual_vocab={tokenizer.vocab_size}")
    for name, records in splits.items():
        total_tokens = 0
        total_bytes = 0
        total_chars = 0
        for record in records:
            s = record["text"]
            tokens = tokenizer.encode(s)
            assert tokenizer.decode(tokens) == s
            total_tokens += len(tokens)
            total_bytes += len(s.encode("utf-8"))
            total_chars += len(s)
        print(f"{name}: docs={len(records)} bytes={total_bytes} tokens={total_tokens} "
              f"bytes/token={total_bytes/total_tokens:.3f} tokens/codepoint={total_tokens/total_chars:.3f} roundtrip=PASS")
    print("Saved and reloaded artifacts/tokenizer_sample.json (sample tokenizer, not LM weights).")

if __name__ == "__main__":
    main()
