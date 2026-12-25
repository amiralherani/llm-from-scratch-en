"""CH39 educational local chat-format inference, no tool execution or serving."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.capstone_inference import configure_cpu_runtime
from arabic_llm.ch39_eval import ROOT, STAGES, file_sha, require
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest


def infer(stage: str, prompt: str, *, system: str | None = None,
          max_new_tokens: int = 72, root: Path = ROOT,
          artifact_dir: Path | None = None) -> dict:
    """A checked load: no change to a weight or the tokenizer, and no tool call from JSON."""
    from arabic_llm.ch39_train import load_ch39_base, load_ch39_aligned
    require(stage in STAGES and type(max_new_tokens) is int and max_new_tokens > 0,
            "invalid stage or generation budget")
    root = Path(root)
    artifact_dir = Path(artifact_dir or root/"artifacts/ch39")
    configure_cpu_runtime()
    if stage == "base":
        model, tok, meta = load_ch39_base(root=root)
        checkpoint = root/"artifacts/ch38/terminal.ckpt"
    else:
        model, tok, meta = load_ch39_aligned(stage, root=root, artifact_dir=artifact_dir)
        checkpoint = artifact_dir/f"{stage}.ckpt"
    before, checkpoint_sha = model_digest(model), file_sha(checkpoint)
    messages = ((Message("system",system),) if system is not None else ())+(Message("user",prompt),)
    ids = encode_prompt(tok,messages,max_tokens=model.config.context_length).ids
    require(len(ids)+max_new_tokens <= model.config.context_length,
            "prompt plus requested completion exceeds context; no truncation")
    engine = CachedInferenceEngine(model,tok,tokenizer_path=root/"artifacts/ch38/tokenizer.json")
    result = engine.generate_ids(ids,sampling=SamplingConfig(),max_new_tokens=max_new_tokens,seed=3903)
    require(model_digest(model)==before and file_sha(checkpoint)==checkpoint_sha, "model mutated")
    return {"stage": stage, "checkpoint_sha256": checkpoint_sha, "model_sha256": before,
            "messages": [asdict(m) for m in messages], "result": asdict(result),
            "scope": "educational local checkpoint; no tool execution; quality not guaranteed"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, default="dpo")
    p.add_argument("--prompt", required=True)
    p.add_argument("--system")
    p.add_argument("--max-new-tokens", type=int, default=72)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--artifact-dir", type=Path)
    a=p.parse_args()
    result=infer(a.stage,a.prompt,system=a.system,max_new_tokens=a.max_new_tokens,
                 root=a.root,artifact_dir=a.artifact_dir)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False))
