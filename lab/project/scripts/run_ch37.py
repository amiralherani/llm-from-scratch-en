"""CH37: corpus -> train-only tokenizer -> model -> smoke -> checkpoint -> HTTP/CLI.

It is not the final CH38 training experiment or a quality evaluation. The timing and PID are separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import http.client
import json
import multiprocessing as mp
from pathlib import Path
import platform
import subprocess
import sys
from threading import Thread
from time import perf_counter

from arabic_llm.capstone_data import prepare_capstone_data
from arabic_llm.capstone_inference import (
    ROOT, BOUND_FILES, CHECKPOINT_NAME, MANIFEST_NAME, MANIFEST_FORMAT,
    PROMPT_FORMAT, build_request_plan, configure_cpu_runtime, file_sha,
    make_capstone_backend, require, verify_restore_and_cache,
)
from arabic_llm.capstone_train import build_plan, train_smoke, restore_smoke
from arabic_llm.serving_http import LocalServingHTTPServer, LOOPBACK
from arabic_llm.serving_protocol import validate_worker_response
from arabic_llm.serving_worker import ServingSupervisor

DEFAULT_OUT = ROOT/"artifacts/ch37"
TIMING_NAME = "timing.json"
FILES = (*BOUND_FILES, MANIFEST_NAME, "inference_report.json", "runs.jsonl",
         "summary.csv", "cli_smoke.json", "report.json")


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False,
                               allow_nan=False)+"\n", encoding="utf-8")


def json_bytes(data) -> bytes:
    return json.dumps(data, separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def project_response(response: dict) -> dict:
    return {k: v for k, v in response.items() if k not in ("timing", "worker_pid")}


@contextmanager
def listener(supervisor):
    with LocalServingHTTPServer(supervisor.submit, port=0, max_handlers=8) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


def post(port: int, request: dict):
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=60.0)
    start = perf_counter()
    try:
        conn.request("POST", "/v1/generate", body=json_bytes(request),
                     headers={"Content-Type":"application/json"})
        reply = conn.getresponse()
        raw = reply.read()
        return reply.status, json.loads(raw), perf_counter()-start
    finally:
        conn.close()


def run_http(out: Path, requests: list[dict], inference: dict):
    expected = {r["request_id"]: r["cached"] for r in inference["records"]}
    rows, times = [], []
    with ServingSupervisor(
        make_capstone_backend, factory_args=(out, ROOT),
        startup_timeout_s=45.0, generation_timeout_s=5.0, max_pending=4,
    ) as supervisor:
        with listener(supervisor) as port:
            for row in requests:
                rid = row["request"]["request_id"]
                code, response, elapsed = post(port, row["request"])
                validate_worker_response(response, rid)
                kept = project_response(response)
                if row["expected_status"] == "ok":
                    require(code == 200 and kept["status"] == "ok"
                            and kept["result"] == expected[rid],
                            "fresh spawned HTTP worker differs from local generation")
                else:
                    require(code == 422 and kept["status"] == "error"
                            and kept["error"]["code"] == "context_limit"
                            and "result" not in kept, "context rejection missing")
                pid = response["worker_pid"]
                require(type(pid) is int and pid > 0, "worker PID missing")
                rows.append({**row, "http_status": code, "response": kept})
                times.append({"request_id": rid, "worker_pid": pid,
                              "end_to_end_s": elapsed, **response["timing"]})
    pids = {t["worker_pid"] for t in times}
    require(len(pids)==1 and times[0]["startup_s"]>0
            and all(t["startup_s"]==0 for t in times[1:]),
            "unexpected worker replacement")
    require(supervisor.snapshot()["worker_pid"] is None
            and not pids.intersection(p.pid for p in mp.active_children()),
            "worker was not reaped")
    require(rows[0]["response"]["result"] == rows[-1]["response"]["result"],
            "repeat request differs")
    return rows, times


def run_cli(out: Path, row: dict) -> tuple[dict, dict]:
    # a separate process with spawn inside it; the training process's weights do not stay in memory.
    start = perf_counter()
    proc = subprocess.run(
        [sys.executable, str(ROOT/"scripts/serve_ch37.py"), "--artifact-dir", str(out),
         "generate"], input=json_bytes(row["request"]), capture_output=True,
        cwd=ROOT, timeout=90, check=True,
    )
    response = json.loads(proc.stdout)
    elapsed = perf_counter()-start
    validate_worker_response(response, row["request"]["request_id"])
    kept = project_response(response)
    require(kept == row["response"], "CLI differs from HTTP")
    return {"request": row["request"], "response": kept, "http_comparison":"exact",
            "exit_code": proc.returncode, "status":"PASS"}, {
        "worker_pid":response["worker_pid"], "end_to_end_s":elapsed, **response["timing"]}


def write_rows(out: Path, rows: list[dict]) -> None:
    (out/"runs.jsonl").write_bytes(b"".join(json_bytes(r)+b"\n" for r in rows))
    with (out/"summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["request_id","language","http_status","prompt_tokens","requested",
                         "generated_tokens","forward_calls","cached_positions","peak_kv_bytes",
                         "stop_or_error"])
        for r in rows:
            result = r["response"].get("result")
            writer.writerow([r["request"]["request_id"],r["language"],r["http_status"],
                             len(r["prompt_ids"]),r["request"]["max_new_tokens"],
                             "" if result is None else result["generated_tokens"],
                             "" if result is None else result["forward_calls"],
                             "" if result is None else result["forward_token_positions"],
                             "" if result is None else result["peak_cache_bytes"],
                             r["response"]["error"]["code"] if result is None else result["stop_reason"]])


def run(out: Path = DEFAULT_OUT) -> dict:
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "CH37 requires an empty output directory")
    configure_cpu_runtime()
    start = perf_counter()
    prepared = prepare_capstone_data(out, root=ROOT)
    requests = build_request_plan(prepared)
    # the inference plan is independent, pinned before any weight update.
    write_json(out/"request_plan.json", requests)
    plan = build_plan(prepared)
    prepared_s = perf_counter()-start

    start = perf_counter()
    trained = train_smoke(plan, out/CHECKPOINT_NAME)
    training_s = perf_counter()-start
    train = trained.report
    write_json(out/"training_report.json", train)
    manifest = {
        "format":MANIFEST_FORMAT, "config_sha256":prepared.config_sha256,
        "model_sha256":train["final_model_sha256"],
        "checkpoint_sha256":train["checkpoint_sha256"],
        "binding":plan.binding.to_dict(),
        "files":{name:file_sha(out/name) for name in BOUND_FILES},
    }
    write_json(out/MANIFEST_NAME, manifest)

    start = perf_counter()
    reloaded = restore_smoke(plan, out/CHECKPOINT_NAME,
                             expected_sha256=manifest["checkpoint_sha256"])
    require(reloaded.engine.model is not trained.model, "reload aliases original model")
    inference = verify_restore_and_cache(trained.model, reloaded.engine.model,
                                         prepared, requests, manifest["checkpoint_sha256"])
    write_json(out/"inference_report.json", inference)
    verification_s = perf_counter()-start

    rows, times = run_http(out, requests, inference)
    write_rows(out, rows)
    cli, cli_time = run_cli(out, rows[0])
    write_json(out/"cli_smoke.json", cli)

    statuses = dict(Counter(str(r["http_status"]) for r in rows))
    require(statuses == {"200":4,"422":2}, "HTTP coverage changed")
    require(all(file_sha(out/name)==digest for name,digest in manifest["files"].items()),
            "bound input or checkpoint changed during serving")
    report = {
        "chapter":37, "version":1, "status":"PASS", "scope":"educational_smoke_only",
        "model":prepared.profile.to_dict(), "parameters":train["parameters"],
        "config_sha256":prepared.config_sha256,
        "initial_model_sha256":train["initial_model_sha256"],
        "model_sha256":manifest["model_sha256"],
        "checkpoint_sha256":manifest["checkpoint_sha256"],
        "checkpoint_bytes":train["checkpoint_bytes"],
        "historical_weights_loaded":0,
        "training":{
            "attempted_windows":train["attempted_windows"],
            "successful_updates":train["successful_updates"],
            "trained_targets":train["trained_targets"],
            "train_targets_per_epoch":train["train_targets_per_epoch"],
            "val_targets_per_pass":train["val_targets_per_pass"],
            "initial_train_nll":train["observations"][0]["train"]["mean_nll"],
            "final_train_nll":train["observations"][-1]["train"]["mean_nll"],
            "initial_val_nll":train["observations"][0]["val"]["mean_nll"],
            "final_val_nll":train["observations"][-1]["val"]["mean_nll"],
            "selection":"terminal fixed epoch; no checkpoint selection",
            "test_tokens_encoded":train["test_tokens_encoded"],
            "test_model_forwards":train["test_model_forwards"],
        },
        "inference": {k:v for k,v in inference.items()
                      if k not in ("records","model_sha256","checkpoint_sha256")},
        "http_status_counts":statuses, "http_new_process_rebind":True,
        "http_worker_reused":True, "http_worker_reaped":True, "http_repeat_equal":True,
        "cli_fresh_process_exact":True, "prompt_framing":PROMPT_FORMAT,
        "files": {name:file_sha(out/name) for name in FILES if name!="report.json"},
        "limitations":[
            "Tiny original bilingual corpus; no generalization or answer-quality claim.",
            "Text continuation only; not SFT or an assistant. CH38 remains untrained.",
            "CPU FP32 one-thread deterministic mode; no CUDA/Windows verification.",
            "HTTP loopback serial worker; no production service, real batching or tool calls.",
            "Timing and process IDs intentionally separate; not a throughput benchmark.",
        ],
    }
    write_json(out/"report.json", report)
    write_json(out/TIMING_NAME, {
        "chapter":37, "python":platform.python_version(), "platform":platform.platform(),
        "data_and_plan_s":prepared_s, "training_and_save_s":training_s,
        "restore_and_verify_s":verification_s, "http_requests":times,
        "cli":cli_time, "note":"Nondeterministic observations; no performance benchmark.",
    })
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    run(args.output_dir)


if __name__ == "__main__":
    main()
