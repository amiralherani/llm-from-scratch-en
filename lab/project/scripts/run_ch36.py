"""CH36: a real loopback service experiment, with a deterministic repeat of the non-time fields."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import sha256
import http.client
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import threading
from time import perf_counter, sleep

from arabic_llm.serving_http import LOOPBACK, LocalServingHTTPServer
from arabic_llm.serving_protocol import parse_request
from arabic_llm.serving_worker import ServingSupervisor
from arabic_llm.serving_model import (
    CHECKPOINT_SHA256, MODEL_SHA256, TOKENIZER_PATH, CONTEXT_LENGTH,
    KV_BYTES_PER_POSITION, frame_prompt, make_model_backend,
)
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/inference/ch36.json"
CONFIG_SHA256 = "07f6b36d60bad02615f416eff215fb11aa9a7323f441a76f39fb2ebcd078606d"
FILES = ("ch36_report.json", "ch36_runs.jsonl", "ch36_summary.csv")
TIMING_FILE = "ch36_timing.json"
TIME_FIELDS = ("tokenization_s", "prefill_s", "decode_s")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def canonical(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def pretty(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                               allow_nan=False, indent=2) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load_config():
    require(digest(CONFIG) == CONFIG_SHA256, "CH36 config SHA mismatch")
    cfg = json.loads(CONFIG.read_bytes())
    for key, ref in cfg["references"].items():
        p = ROOT / ref["path"]
        require(p.resolve().is_relative_to(ROOT) and digest(p) == ref["sha256"],
                "CH36 source mismatch: " + key)
    require(cfg["model"]["model_sha256"] == MODEL_SHA256 and
            cfg["references"]["checkpoint"]["sha256"] == CHECKPOINT_SHA256 and
            cfg["model"]["context_length"] == CONTEXT_LENGTH and
            cfg["model"]["kv_bytes_per_position"] == KV_BYTES_PER_POSITION,
            "CH36 frozen profile mismatch")
    return cfg


def load_data(cfg, tokenizer):
    path = ROOT / cfg["references"]["requests"]["path"]
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(records) == cfg["budget"]["requests"], "CH36 coverage")
    seen = set()
    for row in records:
        request = parse_request(canonical(row["request"]))
        require(request.request_id not in seen, "CH36 duplicate ID")
        seen.add(request.request_id)
        prompt_ids = frame_prompt(tokenizer, request.prompt)
        require(len(prompt_ids) == row["expected_prompt_tokens"], "CH36 prompt plan changed")
        reserve = len(prompt_ids) + request.max_new_tokens
        require(row["expected_status"] == ("ok" if reserve <= CONTEXT_LENGTH else "context_limit"),
                "CH36 invalid context plan")
    require(Counter(r["expected_status"] for r in records) ==
            Counter({"ok": cfg["budget"]["expected_accepted"],
                     "context_limit": cfg["budget"]["expected_context_rejections"]}),
            "CH36 expected counts changed")
    return records


@contextmanager
def local_listener(supervisor):
    """A real server, and a local temporary port that is not pinned in the report."""
    with LocalServingHTTPServer(supervisor.submit, port=0, max_handlers=8) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


def post(port: int, request: dict, timeout_s: float = 60.0) -> tuple[int, dict, float]:
    # no urllib proxy, no connection outside loopback.
    con = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout_s)
    start = perf_counter()
    try:
        con.request("POST", "/v1/generate", body=canonical(request),
                    headers={"Content-Type": "application/json"})
        res = con.getresponse()
        raw = res.read()
        status = res.status
    finally:
        con.close()
    return status, json.loads(raw), perf_counter() - start


def timing_value(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def observed_row(source, tokenizer, port):
    """We separate the time and PID observations from a record that can be compared deterministically."""
    req = parse_request(canonical(source["request"]))
    prompt = frame_prompt(tokenizer, req.prompt)
    status, response, e2e = post(port, source["request"])
    require(response["request_id"] == req.request_id and response["version"] == 1,
            "invalid response linkage")
    require(all(timing_value(response["timing"][k]) for k in
                ("queue_s", "startup_s", "generation_s")), "invalid supervisor timing")
    pid = response["worker_pid"]
    require(type(pid) is int and pid > 0, "missing worker PID")
    kept = {k: v for k, v in response.items() if k not in ("timing", "worker_pid", "result")}
    timing = {"id": req.request_id, "worker_pid": pid, "end_to_end_s": e2e,
              **response["timing"]}
    if source["expected_status"] == "ok":
        require(status == 200 and response["status"] == "ok", "expected accepted HTTP 200")
        result = response["result"]
        p, n = len(prompt), len(result["generated_ids"])
        require(1 <= n <= req.max_new_tokens and p+n <= CONTEXT_LENGTH and
                result["prompt_tokens"] == p and result["generated_tokens"] == n and
                result["forward_calls"] == n and result["prefill_calls"] == 1 and
                result["decode_calls"] == n-1 and result["prefill_token_positions"] == p and
                result["decode_token_positions"] == n-1 and
                result["forward_token_positions"] == p+n-1 and
                result["peak_cache_bytes"] == KV_BYTES_PER_POSITION*(p+n-1) and
                result["model_sha256"] == MODEL_SHA256 and
                result["checkpoint_sha256"] == CHECKPOINT_SHA256, "cache/accounting mismatch")
        require(all(timing_value(result[k]) for k in TIME_FIELDS), "invalid engine timing")
        require(sum(result[k] for k in TIME_FIELDS) <= response["timing"]["generation_s"],
                "stage timing exceeds generation roundtrip")
        require("prompt" not in result and "prompt_ids" not in result, "response echoes prompt")
        timing.update({k: result[k] for k in TIME_FIELDS})
        kept["result"] = {k: v for k, v in result.items() if k not in TIME_FIELDS}
    else:
        require(status == 422 and response["status"] == "error" and
                response["error"]["code"] == "context_limit" and
                "result" not in response, "expected HTTP context rejection")
        timing.update({k: None for k in TIME_FIELDS})
    return {
        "request": source["request"], "language": source["language"],
        "expected_status": source["expected_status"], "prompt_ids": list(prompt),
        "http_status": status, "response": kept,
    }, timing


class TimeoutFixture:
    """For the experiment only; it cannot be reached in the service's real factory."""
    def __call__(self, request):
        if request.prompt == "fixture slow":
            sleep(5.0)
        return {"fixture": "normal"}


def make_timeout_fixture():
    return TimeoutFixture()


def run_timeout_fixture():
    rows = []
    timings = []
    pid_first = None
    old_reaped = False
    with ServingSupervisor(make_timeout_fixture, max_pending=1, startup_timeout_s=10.0,
                           generation_timeout_s=.25) as supervisor:
        with local_listener(supervisor) as port:
            for i, text in enumerate(("fixture warm", "fixture slow", "fixture recover")):
                req = {"version": 1, "request_id": "fixture-" + str(i),
                       "prompt": text, "max_new_tokens": 1}
                status, res, e2e_s = post(port, req)
                pid = res["worker_pid"]
                if i == 0:
                    require(status == 200 and res["status"] == "ok", "fixture warm failed")
                    pid_first = pid
                elif i == 1:
                    require(status == 504 and res["error"]["code"] == "generation_timeout"
                            and pid == pid_first, "fixture timeout failed")
                    old_reaped = (supervisor.snapshot()["worker_pid"] is None
                                  and pid_first not in {p.pid for p in mp.active_children()})
                    require(old_reaped and e2e_s < 5.0, "slow fixture not interrupted and reaped")
                else:
                    require(status == 200 and res["status"] == "ok" and pid != pid_first,
                            "fixture recovery failed")
                rows.append({"id": req["request_id"], "http_status": status,
                             "status": res["status"], "error": res.get("error")})
                timings.append({"id": req["request_id"], "worker_pid": pid,
                                "end_to_end_s": e2e_s, **res["timing"]})
    clean_shutdown = supervisor.snapshot()["worker_pid"] is None
    require(clean_shutdown, "fixture worker left behind")
    return {"rows": rows, "old_reaped": old_reaped,
            "new_pid_on_recovery": True, "clean_shutdown": clean_shutdown,
            "synthetic_delay_s": 5.0, "generation_deadline_s": .25}, timings


def run(out: Path):
    cfg = load_config()
    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    planned = load_data(cfg, tokenizer)
    rows, timings = [], []
    with ServingSupervisor(make_model_backend, **cfg["supervisor"]) as supervisor:
        with local_listener(supervisor) as port:
            # an ordered list of independent requests; no tensor batching.
            for record in planned:
                row, timing = observed_row(record, tokenizer, port)
                rows.append(row)
                timings.append(timing)
    require(supervisor.snapshot()["worker_pid"] is None, "real worker left behind")
    reused = len({t["worker_pid"] for t in timings}) == 1
    require(reused and timings[0]["startup_s"] > 0 and
            all(t["startup_s"] == 0 for t in timings[1:]), "worker reload unexpectedly")
    accepted = [r["response"]["result"] for r in rows if r["response"]["status"] == "ok"]
    require(accepted[0] == accepted[-1], "repeat not identical")
    counts = Counter(r["http_status"] for r in rows)
    require(counts == {200: 8, 422: 2}, "real HTTP coverage")
    fixture, fixture_timings = run_timeout_fixture()

    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / FILES[1]
    runs_path.write_bytes(b"".join(canonical(r)+b"\n" for r in rows))
    with (out / FILES[2]).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "language", "http_status", "prompt_tokens", "max_new_tokens",
                         "generated_tokens", "forward_calls", "forward_token_positions",
                         "peak_cache_bytes", "stop_or_error"])
        for row in rows:
            result = row["response"].get("result")
            writer.writerow([row["request"]["request_id"], row["language"], row["http_status"],
                             len(row["prompt_ids"]), row["request"]["max_new_tokens"],
                             result["generated_tokens"] if result else "",
                             result["forward_calls"] if result else "",
                             result["forward_token_positions"] if result else "",
                             result["peak_cache_bytes"] if result else "",
                             result["stop_reason"] if result else row["response"]["error"]["code"]])
    report = {
        "chapter": 36, "version": 1, "status": "PASS", "config_sha256": CONFIG_SHA256,
        "runs_sha256": digest(runs_path), "summary_sha256": digest(out / FILES[2]),
        "budget": cfg["budget"], "model": cfg["model"], "model_checkpoint_sha256": CHECKPOINT_SHA256,
        "prompt_framing": cfg["prompt_framing"], "batch_semantics": cfg["batch_semantics"],
        "transport": "HTTP/1.1 loopback, POST /v1/generate",
        "http_status_counts": {str(k): n for k, n in sorted(counts.items())},
        "model_worker_reuse": reused, "model_worker_clean_shutdown": True,
        "repeat_identical": True, "synthetic_timeout_fixture": fixture,
        "totals": {k: sum(r[k] for r in accepted) for k in
                   ("generated_tokens", "prompt_tokens", "forward_calls",
                    "forward_token_positions", "prefill_calls", "decode_calls",
                    "prefill_token_positions", "decode_token_positions")},
        "max_peak_cache_bytes": max(r["peak_cache_bytes"] for r in accepted),
        "stop_reason_counts": dict(Counter(r["stop_reason"] for r in accepted)),
        "utf8_valid_count": sum(bool(r["utf8_valid"]) for r in accepted),
        "limitations": [
            "Serial list of requests, not tensor batching; no throughput benchmark.",
            "Wall timeout and recovery verified only against a synthetic sleeping backend.",
            "No model selection, training, historical test forwards or tool calls.",
            "No model quality conclusion; requests are original synthetic routing fixtures.",
            "Timing/PIDs are observations in a separate artifact, not deterministic evidence.",
        ],
    }
    pretty(out / FILES[0], report)
    pretty(out / TIMING_FILE, {
        "chapter": 36, "python": platform.python_version(), "platform": platform.platform(),
        "note": "Per-run wall observations, not benchmarks; startup includes verified lineage load and process launch. "
                "prefill/decode time only the cache.forward calls; generation_s includes entire request IPC roundtrip.",
        "real_requests": timings, "timeout_fixture": fixture_timings,
    })
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
