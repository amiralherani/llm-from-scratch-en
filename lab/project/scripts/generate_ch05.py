"""Generate from saved CH05 weights without training or reading the corpus."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from arabic_llm.bigram import generate_ids
from arabic_llm.bigram_checkpoint import load_bigram_checkpoint
from arabic_llm.tensor_batch import load_frozen_tokenizer
from run_ch05 import CONFIG, CONFIG_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"artifacts/ch05")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("experiment config mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    tok = load_frozen_tokenizer(expected_sha256=cfg["tokenizer_sha256"],
                                expected_vocab_size=cfg["vocab_size"])
    model = load_bigram_checkpoint(args.checkpoint_dir, expected_vocab_size=tok.vocab_size,
                                  expected_tokenizer_sha256=cfg["tokenizer_sha256"],
                                  expected_experiment_sha256=CONFIG_SHA256)
    prompt = [tok.BOS_ID,*tok.encode(args.prompt)]
    full = generate_ids(model, prompt, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, seed=args.seed,
                        forbidden_ids=(tok.PAD_ID,tok.BOS_ID), eos_id=tok.EOS_ID)
    generated = full[len(prompt):]
    try:
        decoded = tok.decode(full, errors="strict")
        strict = True
    except UnicodeDecodeError:
        decoded = tok.decode(full, errors="replace")
        strict = False
    print(json.dumps({
        "prompt": args.prompt, "prompt_ids": prompt, "generated_ids": generated,
        "display_text": decoded, "strict_utf8_decode_success": strict,
        "eos_reached": bool(generated and generated[-1]==tok.EOS_ID),
        "temperature": args.temperature, "seed": args.seed,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
