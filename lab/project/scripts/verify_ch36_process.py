"""An independent local proof of the CH36 scheduling and the real deadline, on stand-ins that do not call the model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time

from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import ServingSupervisor

ROOT = Path(__file__).resolve().parents[1]
SLEEP_SECONDS = 30
STARTUP_TIMEOUT_S = 0.75
GENERATION_TIMEOUT_S = 0.4


class LocalFixture:
    """The trusted stand-in inside this script only, not a path in the HTTP service."""

    def __init__(self, started=None, release=None):
        self.started, self.release = started, release
        self.count = 0

    def __call__(self, request):
        self.count += 1
        if request.prompt == "hang-fixture":
            time.sleep(SLEEP_SECONDS)
        if request.prompt == "barrier-fixture":
            self.started.set()
            if not self.release.wait(15):
                raise RuntimeError("fixture barrier not released")
        return {"text": "local stand-in", "call_index": self.count, "pid": os.getpid()}


def make_local_fixture(started=None, release=None):
    return LocalFixture(started, release)


def make_slow_startup_fixture():
    time.sleep(SLEEP_SECONDS)
    return LocalFixture()


def request(request_id, prompt="normal-fixture"):
    return ServingRequest(request_id=request_id, prompt=prompt, max_new_tokens=1)


def code(response):
    return response.get("error", {}).get("code")


def pid_status(pid):
    """After join we check the multiprocessing process list; on POSIX also whether the PID exists."""
    if type(pid) is not int:
        return {"valid_pid": False, "absent_from_active_children": False,
                "posix_pid_missing": None}
    absent = pid not in {child.pid for child in mp.active_children()}
    missing = None
    if os.name == "posix":
        try:
            os.kill(pid, 0)  # a probe only; zero sends no signal.
        except ProcessLookupError:
            missing = True
        except PermissionError:
            missing = False
        else:
            missing = False
    return {"valid_pid": True, "absent_from_active_children": absent,
            "posix_pid_missing": missing}


def reaped(check):
    return (check["valid_pid"] and check["absent_from_active_children"]
            and check["posix_pid_missing"] is not False)


def timed_submit(service, req):
    start = time.monotonic()
    response = service.submit(req)
    return response, time.monotonic() - start


def wait_pending(service, count):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if service.snapshot()["pending"] == count:
            return
        time.sleep(0.005)
    raise RuntimeError("pending count did not reach fixture target")


def generation_fixture():
    with ServingSupervisor(make_local_fixture,
                           generation_timeout_s=GENERATION_TIMEOUT_S) as service:
        initial, initial_elapsed = timed_submit(service, request("initial"))
        expired, expired_elapsed = timed_submit(service, request("hang", "hang-fixture"))
        old_pid = initial["worker_pid"]
        old_status = pid_status(old_pid)
        after, after_elapsed = timed_submit(service, request("after-timeout"))
        new_pid = after["worker_pid"]
    new_status = pid_status(new_pid)
    assertions = {
        "initial_success": initial["status"] == "ok",
        "generation_timeout_error": code(expired) == "generation_timeout",
        "expired_same_pid": expired["worker_pid"] == old_pid,
        "generation_timeout_precedes_fixture_sleep":
            GENERATION_TIMEOUT_S * 0.95 <= expired_elapsed < SLEEP_SECONDS,
        "old_pid_reaped_before_retry": reaped(old_status),
        "recovery_success": after["status"] == "ok",
        "new_worker_pid": type(new_pid) is int and new_pid != old_pid,
        "recovery_fresh_backend": after.get("result", {}).get("call_index") == 1,
        "recovery_worker_reaped_on_close": reaped(new_status),
    }
    observed = {
        "initial": initial, "initial_submit_wall_s": initial_elapsed,
        "timeout": expired, "timeout_submit_wall_s": expired_elapsed,
        "old_pid_check_before_retry": old_status,
        "recovery": after, "recovery_submit_wall_s": after_elapsed,
        "new_pid_check_after_close": new_status,
    }
    return assertions, observed


def startup_fixture():
    with ServingSupervisor(make_slow_startup_fixture,
                           startup_timeout_s=STARTUP_TIMEOUT_S) as service:
        response, elapsed = timed_submit(service, request("startup-hang"))
        after_timeout = pid_status(response["worker_pid"])
    assertions = {
        "startup_timeout_error": code(response) == "startup_timeout",
        "startup_timeout_precedes_fixture_sleep":
            STARTUP_TIMEOUT_S * 0.95 <= elapsed < SLEEP_SECONDS,
        "no_generation_after_startup_timeout": response["timing"]["generation_s"] == 0,
        "startup_pid_reaped_before_close": reaped(after_timeout),
    }
    return assertions, {"timeout": response, "submit_wall_s": elapsed,
                        "pid_check_after_timeout": after_timeout}


def queue_close_fixture():
    ctx = mp.get_context("spawn")
    started, release = ctx.Event(), ctx.Event()
    service = ServingSupervisor(make_local_fixture, factory_args=(started, release),
                                max_pending=2, generation_timeout_s=10)
    observations = {}
    assertions = {}
    try:
        initial = service.submit(request("queue-initial"))
        pid = initial["worker_pid"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            # we hold the worker with a clear signal, not by guessing a sleep length.
            active = pool.submit(service.submit, request("active", "barrier-fixture"))
            try:
                if not started.wait(5):
                    raise RuntimeError("active fixture did not start")
                first = pool.submit(service.submit, request("pending-1"))
                wait_pending(service, 1)
                second = pool.submit(service.submit, request("pending-2"))
                wait_pending(service, 2)
                overflow, overflow_elapsed = timed_submit(service, request("overflow"))
                full_snapshot = service.snapshot()
            finally:
                release.set()
            a, b, c = active.result(15), first.result(15), second.result(15)
            assertions.update(
                queue_full_error=code(overflow) == "queue_full",
                queue_full_does_not_dispatch=overflow["worker_pid"] is None and
                    overflow["timing"]["generation_s"] == 0,
                max_two_pending_one_active=full_snapshot["pending"] == 2 and
                    full_snapshot["active"],
                fifo_completion_indices=[r.get("result", {}).get("call_index")
                                         for r in (a, b, c)] == [2, 3, 4],
                queue_same_pid=all(r["status"] == "ok" and r["worker_pid"] == pid
                                   for r in (a, b, c)),
            )
            observations.update(initial=initial, active=a, pending_1=b, pending_2=c,
                                overflow=overflow, overflow_submit_wall_s=overflow_elapsed,
                                full_snapshot=full_snapshot)

            # on shutdown we reject the waiting one at once and let the active one finish.
            started.clear()
            release.clear()
            active_close = pool.submit(service.submit, request("active-close", "barrier-fixture"))
            try:
                if not started.wait(5):
                    raise RuntimeError("close fixture did not start")
                pending_close = pool.submit(service.submit, request("pending-close"))
                wait_pending(service, 1)
                closer = pool.submit(service.close)
                refused = pending_close.result(5)
                active_still_running = not active_close.done()
                rejected_new = service.submit(request("new-after-close"))
            finally:
                release.set()
            finished_active = active_close.result(15)
            closer.result(15)
            status = pid_status(pid)
            assertions.update(
                close_rejects_pending=code(refused) == "service_closed",
                close_rejects_new=code(rejected_new) == "service_closed",
                pending_rejected_before_active_finishes=active_still_running,
                close_current_active_completes=finished_active["status"] == "ok",
                close_reaps_pid=reaped(status),
                close_state_empty=service.snapshot() == {
                    "pending": 0, "active": False, "closed": True, "worker_pid": None},
            )
            observations.update(close_pending=refused, close_new=rejected_new,
                                close_active=finished_active, close_pid_check=status,
                                closed_snapshot=service.snapshot())
    finally:
        release.set()
        service.close()
    return assertions, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/ch36_process_fixture.json")
    args = parser.parse_args()
    checks, measurements = {}, {}
    for name, run in (("generation", generation_fixture), ("startup", startup_fixture),
                      ("queue_and_close", queue_close_fixture)):
        subset, observed = run()
        checks[name] = subset
        measurements[name] = observed
    passing = all(value for group in checks.values() for value in group.values())
    report = {
        "chapter": 36, "version": 1, "fixture_only": True,
        "status": "PASS" if passing else "FAIL",
        "runtime": {"python": platform.python_version(), "system": platform.system(),
                    "start_method": "spawn"},
        "fixture_limits": {"sleep_s": SLEEP_SECONDS,
                           "generation_timeout_s": GENERATION_TIMEOUT_S,
                           "startup_timeout_s": STARTUP_TIMEOUT_S,
                           "queue_max_pending": 2, "queue_generation_timeout_s": 10},
        "assertions": checks,
        "assertion_count": sum(len(group) for group in checks.values()),
        "observed": measurements,
        "limitations": [
            "PIDs and wall timings vary between runs; compare assertions, not measured values.",
            "The backend is a local fixture, not a frozen language model or a production load test.",
            "A timeout triggers terminate/join and if needed kill; OS scheduling and reaping add time.",
            "Queue admission is bounded, not a separate queue-age deadline or tensor batching.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    if not passing:
        raise RuntimeError("CH36 process fixture gate failed")
    print(f"CH36 process fixture: PASS {report['assertion_count']}/{report['assertion_count']}")


if __name__ == "__main__":
    main()
