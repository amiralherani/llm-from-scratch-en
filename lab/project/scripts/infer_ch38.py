"""CH38 local text continuation CLI. Base model, NOT a chat assistant."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from arabic_llm.capstone_inference import CapstoneBackend, file_sha
from arabic_llm.ch38_data import prepare_ch38_data
from arabic_llm.ch38_train import build_plan, restore_model
from arabic_llm.serving_protocol import ServingRequest, ProtocolError
from arabic_llm.serving_worker import WorkerRequestError
from arabic_llm.sft_checkpoint import model_digest

ROOT = Path(__file__).resolve().parents[1]


def load_backend(bundle, root, temporary_directory):
    """Recreate data/config binding from source; no optimizer update or historical weights."""
    folder = Path(temporary_directory)
    bundle = Path(bundle)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    prepared = prepare_ch38_data(folder, root=root)
    plan = build_plan(prepared, root=Path(root))
    report = json.loads((bundle/"training_report.json").read_bytes())
    if plan.binding.to_dict() != report["binding"]:
        raise ValueError("training report disagrees with independently rebuilt data/config binding")
    for name in ("tokenizer.json","model_config.json","data_manifest.json"):
        if (folder/name).read_bytes() != (bundle/name).read_bytes():
            raise ValueError("rebuilt artifact differs: "+name)
    path = bundle/"terminal.ckpt"
    checkpoint_sha = file_sha(path)
    if checkpoint_sha != report["checkpoint_sha256"]:
        raise ValueError("checkpoint SHA differs from report")
    model = restore_model(plan, path, expected_sha256=checkpoint_sha).engine.model
    if model_digest(model) != report["final_model_sha256"]:
        raise ValueError("restored model SHA differs from report")
    # The tokenizer file must remain accessible for all backend calls.
    # Use the bundle file already verified byte-for-byte with the rebuilt copy.
    tok = model.config.validate_tokenizer(bundle/"tokenizer.json")
    return CapstoneBackend(model, tok, bundle/"tokenizer.json",
                           report["final_model_sha256"], checkpoint_sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"artifacts/ch38")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--request-id", default="local-ch38")
    args = p.parse_args()
    try:
        request = ServingRequest(args.request_id,args.prompt,args.max_new_tokens)
        with TemporaryDirectory(prefix="ch38_cli_") as folder:
            backend = load_backend(args.bundle, ROOT, folder)
            response = {"request_id": request.request_id, "result": backend(request)}
    except (ProtocolError, WorkerRequestError) as error:
        print(json.dumps({"error":{"code":error.code}}, sort_keys=True))
        return 2
    print(json.dumps(response, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
