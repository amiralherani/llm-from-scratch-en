"""Running CH40: generation from a given stage, or a separate deterministic tools experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from arabic_llm.ch40_runtime import (
    ROOT, STAGES, EditionRuntime, authored_tool_demo, validate_request, verify_frozen_files,
)
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def smoke(root: Path) -> dict:
    """Proof that the three stages run; new, uncorrected examples, not a quality measure."""
    cases = (
        ("arabic", ar("run_ch40_16"), None),
        ("english", "Hello!", None),
        ("system_and_user", "Hello!", "Answer briefly."),
    )
    stages = {}
    for stage in STAGES:
        runtime = EditionRuntime(stage, root=root)
        outputs = {
            name: runtime.generate(prompt, system=system, max_new_tokens=8)
            for name, prompt, system in cases
        }
        # the first request after two different requests must return the same result.
        _, prompt, system = cases[0]
        repeated = runtime.generate(prompt, system=system, max_new_tokens=8)
        if repeated != outputs["arabic"]:
            raise RuntimeError("request isolation or greedy reproducibility failed")
        try:
            runtime.generate("Hello!", max_new_tokens=255)
        except ValueError as exc:
            if "exceeds context" not in str(exc):
                raise
        else:
            raise RuntimeError("context guard failed")
        stages[stage] = {
            "outputs": outputs,
            "arabic_repeat_exact": True,
            "context_overflow_rejected": True,
        }
    return {
        "status": "PASS_ENGINEERING_ONLY",
        "scope": "three immutable stages, local CPU generation; non-scored smoke only",
        "model_load_sessions": len(stages),
        "accepted_requests": 4 * len(stages),
        "rejected_requests": len(stages),
        "stages": stages,
        "frozen_files": verify_frozen_files(root),
        "tool_demo": authored_tool_demo(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="local teaching generation, without running tools")
    gen.add_argument("--stage", choices=STAGES, required=True)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--system")
    gen.add_argument("--max-new-tokens", type=int, default=24)
    gen.add_argument("--root", type=Path, default=ROOT)
    sub.add_parser("tool-demo", help="fixed examples of the CH35 tools, without a model")
    ver = sub.add_parser("verify", help="check the eight pinned files")
    ver.add_argument("--root", type=Path, default=ROOT)
    smk = sub.add_parser("smoke", help="a fixed run of the three stages without a quality evaluation")
    smk.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()

    try:
        if args.command == "tool-demo":
            result = authored_tool_demo()
        elif args.command == "verify":
            result = {"status": "PASS", "files": verify_frozen_files(args.root)}
        elif args.command == "smoke":
            result = smoke(args.root)
        else:
            validate_request(args.prompt, args.system, args.max_new_tokens)
            runtime = EditionRuntime(args.stage, root=args.root)
            result = runtime.generate(args.prompt, system=args.system,
                                      max_new_tokens=args.max_new_tokens)
    except (ValueError, OSError) as exc:
        p.exit(2, f"CH40 rejected: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
