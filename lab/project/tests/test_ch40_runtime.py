"""CH40 closure tests: the weights' identity, the isolation of requests, and the execution limits."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from arabic_llm.ch40_runtime import (
    ROOT, CHECKPOINT_PATHS, FROZEN_FILES, MODEL_DIGESTS, STAGES,
    PARAMETERS, CONTEXT_LENGTH, MAX_INPUT_BYTES, TOKENIZER_SHA,
    EditionRuntime, authored_tool_demo, validate_request, verify_frozen_files,
)


class CH40RuntimeContractTests(unittest.TestCase):
    def test_frozen_files_match(self):
        self.assertEqual(dict(FROZEN_FILES), verify_frozen_files())
        self.assertEqual(len(FROZEN_FILES), 8)

    def test_tampered_frozen_file_rejected_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in FROZEN_FILES:
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            name = "artifacts/ch39/training_report.json"
            (root / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                EditionRuntime("sft", root=root)

    def test_stage_required_and_restricted(self):
        with self.assertRaises(TypeError):
            EditionRuntime()
        for stage in (None, "", "auto", "best", True, 1):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                EditionRuntime(stage)

    def test_request_uses_valid_utf8_and_nonblank_text(self):
        validate_request("\u0645\u0631\u062d\u0628\u064b\u0627", "\u0623\u062c\u0628", 24)
        validate_request("Hello!", None, 1)
        for value in (None, "", "   ", True, b"abc", "\ud800"):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                validate_request(value, None, 24)
        with self.assertRaises(ValueError):
            validate_request("Hello!", "  ", 24)

    def test_request_bytes_are_combined_and_bounded(self):
        validate_request("a" * MAX_INPUT_BYTES, None, 5)
        with self.assertRaises(ValueError):
            validate_request("\u063a" * (MAX_INPUT_BYTES // 2 + 1), None, 24)
        with self.assertRaises(ValueError):
            validate_request("a" * MAX_INPUT_BYTES, "a", 24)

    def test_request_budget_requires_nonboolean_integer(self):
        for value in (0, -1, 256, 1.0, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_request("Hello!", None, value)

    def test_host_tools_separate_and_deterministic(self):
        a = authored_tool_demo()
        self.assertEqual(a, authored_tool_demo())
        self.assertEqual(a["model_outputs_consumed"], 0)
        self.assertEqual(a["model_selected_actions"], 0)
        self.assertEqual(a["executed_count"], 1)
        self.assertEqual(a["cases"][0]["result"]["value"], 7)
        self.assertEqual([r["code"] for r in a["cases"][1:]],
                         ["denied", "duplicate_key", "args"])

    def test_cli_stage_is_explicit(self):
        run = subprocess.run(
            [sys.executable, "scripts/run_ch40.py", "generate", "--prompt", "Hello"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("--stage", run.stderr)
        self.assertEqual(run.stdout, "")

    def test_cli_tools_matches_api(self):
        run = subprocess.run(
            [sys.executable, "scripts/run_ch40.py", "tool-demo"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(run.stdout), authored_tool_demo())


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch unavailable")
class CH40RuntimeActualWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtimes = {stage: EditionRuntime(stage) for stage in STAGES}

    def test_three_immutable_weights_have_expected_provenance(self):
        for stage, runtime in self.runtimes.items():
            with self.subTest(stage=stage):
                m = runtime.metadata()
                self.assertEqual(m["stage"], stage)
                self.assertEqual(m["model_sha256"], MODEL_DIGESTS[stage])
                self.assertEqual(m["checkpoint_sha256"], FROZEN_FILES[CHECKPOINT_PATHS[stage]])
                self.assertEqual(m["tokenizer_sha256"], TOKENIZER_SHA)
                self.assertEqual(m["parameters"], PARAMETERS)
                self.assertEqual(m["context_length"], CONTEXT_LENGTH)
                self.assertFalse(m["tool_execution"])
                self.assertIn("0/24", m["quality_warning_ar"])

    def test_actual_bilingual_generation_repeated_without_reload(self):
        for stage, runtime in self.runtimes.items():
            with self.subTest(stage=stage):
                a = runtime.generate("\u0645\u0631\u062d\u0628\u064b\u0627", max_new_tokens=8)
                b = runtime.generate("Hello!", max_new_tokens=8)
                with patch("arabic_llm.ch39_train.load_ch39_base",
                           side_effect=AssertionError("reloaded base")), patch(
                    "arabic_llm.ch39_train.load_ch39_aligned",
                    side_effect=AssertionError("reloaded aligned"),
                ):
                    c = runtime.generate("\u0645\u0631\u062d\u0628\u064b\u0627", max_new_tokens=8)
                self.assertEqual(a, c)
                for out in (a, b):
                    r = out["result"]
                    p, n = len(r["prompt_ids"]), len(r["generated_ids"])
                    self.assertEqual(r["ids"], r["prompt_ids"] + r["generated_ids"])
                    self.assertEqual(r["forward_calls"], n)
                    self.assertEqual(r["forward_token_positions"], p + n - 1)
                    self.assertEqual(r["peak_cache_bytes"], 2048 * (p + n - 1))
                    self.assertLessEqual(p + n, CONTEXT_LENGTH)
                    self.assertTrue(1 <= n <= 8)
                    self.assertFalse(out["tool_execution"])

    def test_context_guard_precedes_generation(self):
        runtime = self.runtimes["base"]
        with patch.object(runtime._engine, "generate_ids",
                          side_effect=AssertionError("generation attempted")):
            with self.assertRaisesRegex(ValueError, "exceeds context"):
                runtime.generate("Hello", max_new_tokens=255)

    def test_runtime_rejects_train_mode(self):
        runtime = self.runtimes["base"]
        runtime._model.train()
        try:
            with self.assertRaisesRegex(ValueError, "identity or execution contract"):
                runtime.generate("Hello", max_new_tokens=2)
        finally:
            runtime._model.eval()

    def test_generation_does_not_parse_or_execute_tools(self):
        runtime = self.runtimes["sft"]
        with patch("arabic_llm.ch40_runtime.parse_envelope",
                   side_effect=AssertionError("parsed generated text")), patch(
            "arabic_llm.ch40_runtime.execute_call",
            side_effect=AssertionError("executed generated text"),
        ):
            out = runtime.generate('{"type":"call","tool":"add","args":{"a":3,"b":4}}',
                                   max_new_tokens=8)
        self.assertFalse(out["tool_execution"])

    def test_dpo_previous_released_smoke_parity(self):
        # a recheck, not a new quality test: the old request and the same result.
        old = json.loads((ROOT / "artifacts/ch39/cli_smoke.json").read_bytes())
        out = self.runtimes["dpo"].generate(
            old["messages"][-1]["content"], max_new_tokens=24
        )
        self.assertEqual(json.loads(json.dumps(out["result"])), old["result"])

    def test_model_and_files_unchanged_after_requests(self):
        for runtime in self.runtimes.values():
            runtime._check_identity()
        self.assertEqual(verify_frozen_files(), dict(FROZEN_FILES))


if __name__ == "__main__":
    unittest.main()
