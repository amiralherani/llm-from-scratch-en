"""Independent generation from the saved CH11 weights, without training or reading the text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from arabic_llm.classical_checkpoint import load_classical_checkpoint
from arabic_llm.classical_generation import generate_ids
from arabic_llm.tensor_batch import load_frozen_tokenizer
from run_ch11 import CONFIG, CONFIG_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"artifacts/ch11")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("experiment configuration mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    tok = load_frozen_tokenizer(expected_sha256=cfg["tokenizer_sha256"],
                                expected_vocab_size=cfg["model"]["vocab_size"])
    net, meta = load_classical_checkpoint(args.checkpoint_dir,
        expected_tokenizer_sha256=cfg["tokenizer_sha256"],
        expected_training_config_sha256=CONFIG_SHA256)
    prompt=[tok.BOS_ID,*tok.encode(args.prompt)]
    full=generate_ids(net,prompt,max_new_tokens=args.max_new_tokens,
                      seed=args.seed,temperature=args.temperature,
                      top_k=None if args.greedy else args.top_k,greedy=args.greedy)
    continuation=full[len(prompt):]
    try:
        rendered=tok.decode(full,errors="strict")
        strict=True
    except UnicodeDecodeError:
        rendered=tok.decode(full,errors="replace")
        strict=False
    result={"prompt":args.prompt,"prompt_ids":prompt,"generated_ids":continuation,
            "display_text":rendered,"strict_utf8_decode_success":strict,
            "eos_reached":bool(continuation and continuation[-1]==tok.EOS_ID),
            "context_limit_reached":len(full)==net.config.max_context,
            "mode":"greedy" if args.greedy else "sample",
            "seed":args.seed,"checkpoint_epoch":meta["epoch"]}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
