"""CH36: tests of the spawn worker with local stand-ins, separate from the language model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
import signal
import threading
import time
import unittest

from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import ServingSupervisor, WorkerRequestError
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


# these stand-ins come from the test file only; they are not a path that the CLI or HTTP accepts.
class FixtureBackend:
    def __init__(self):
        self.calls = 0

    def __call__(self, request):
        self.calls += 1
        command = request.prompt
        if command == "hang":
            time.sleep(30)
        if command == "ignore_term":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            time.sleep(30)
        if command == "slow":
            time.sleep(0.6)
        if command == "crash":
            os._exit(12)
        if command == "fail":
            raise RuntimeError("secret internal detail")
        if command == "context":
            raise WorkerRequestError("context_limit", "private prompt")
        if command == "bad_result":
            return [1, 2]
        if command == "nonfinite":
            return {"value": float("nan")}
        if command == "oversize":
            return {"value": "X" * 70_000}
        if command == "oversize_envelope":
            # the inner size is fine, but the outer reply with the measurements is larger than the limit.
            return {"value": "X" * 65_450}
        return {"text": "\u0646\u0635 \u062a\u062c\u0631\u064a\u0628\u064a", "count": self.calls, "pid": os.getpid()}


def make_fixture():
    return FixtureBackend()


def slow_factory():
    time.sleep(30)
    return FixtureBackend()


def bad_factory():
    raise RuntimeError("private startup traceback")


def bad_backend_factory():
    return 17


def req(prompt="hello", request_id="r"):
    return ServingRequest(request_id=request_id, prompt=prompt, max_new_tokens=2)


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met before test deadline")


class ServingWorkerTests(unittest.TestCase):
    def assert_reaped(self, pid):
        self.assertIsInstance(pid, int)
        self.assertNotIn(pid, [p.pid for p in mp.active_children()])
        if os.name == "posix":
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)  # an observation check only; it sends no real signal.

    def assert_error(self, response, code, request_id="r"):
        self.assertEqual(response["version"], 1)
        self.assertEqual(response["request_id"], request_id)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["code"], code)
        self.assertNotIn("result", response)
        self.assertEqual(set(response["timing"]), {"queue_s", "startup_s", "generation_s"})
        self.assertTrue(all(v >= 0 for v in response["timing"].values()))
        self.assertNotIn("private", json.dumps(response))
        self.assertNotIn("secret", json.dumps(response))

    def test_reuse_pid_and_collect_close(self):
        with ServingSupervisor(make_fixture) as service:
            self.assertIsNone(service.snapshot()["worker_pid"])
            first = service.submit(req(ar("marhaban"), "a"))
            second = service.submit(req("hello", "b"))
            pid = first["worker_pid"]
            self.assertEqual(first["status"], "ok")
            self.assertEqual(second["status"], "ok")
            self.assertEqual(first["request_id"], "a")
            self.assertEqual(second["request_id"], "b")
            self.assertEqual(first["result"]["text"], "\u0646\u0635 \u062a\u062c\u0631\u064a\u0628\u064a")
            self.assertEqual(first["result"]["pid"], pid)
            self.assertEqual(second["worker_pid"], pid)
            self.assertEqual(first["result"]["count"], 1)
            self.assertEqual(second["result"]["count"], 2)
            self.assertGreater(first["timing"]["startup_s"], 0)
            self.assertEqual(second["timing"]["startup_s"], 0)
            self.assertGreater(first["timing"]["generation_s"], 0)
        self.assert_reaped(pid)
        self.assertTrue(service.snapshot()["closed"])
        self.assertIsNone(service.snapshot()["worker_pid"])
        self.assert_error(service.submit(req()), "service_closed")
        service.close()  # idempotent

    def test_actual_timeout_terminates_and_next_request_recovers(self):
        with ServingSupervisor(make_fixture, generation_timeout_s=0.25) as service:
            first = service.submit(req())
            pid = first["worker_pid"]
            start = time.monotonic()
            failure = service.submit(req("hang"))
            elapsed = time.monotonic() - start
            self.assert_error(failure, "generation_timeout")
            self.assertEqual(failure["worker_pid"], pid)
            self.assertGreaterEqual(elapsed, 0.20)
            self.assertLess(elapsed, 5.0)  # a stand-in that sleeps 30 seconds without ending.
            self.assertIsNone(service.snapshot()["worker_pid"])
            self.assert_reaped(pid)
            recovery = service.submit(req())
            self.assertEqual(recovery["status"], "ok")
            self.assertNotEqual(recovery["worker_pid"], pid)
            self.assertEqual(recovery["result"]["count"], 1)
            recovery_pid = recovery["worker_pid"]
        self.assert_reaped(recovery_pid)

    @unittest.skipUnless(os.name == "posix", "POSIX SIGTERM escalation fixture")
    def test_timeout_escalates_to_kill(self):
        with ServingSupervisor(make_fixture, generation_timeout_s=0.35) as service:
            ready = service.submit(req())
            result = service.submit(req("ignore_term"))
            self.assert_error(result, "generation_timeout")
            self.assertEqual(result["worker_pid"], ready["worker_pid"])
            self.assert_reaped(ready["worker_pid"])

    def test_startup_timeout_terminates_without_generation(self):
        with ServingSupervisor(slow_factory, startup_timeout_s=0.3) as service:
            start = time.monotonic()
            first = service.submit(req())
            self.assertLess(time.monotonic() - start, 5.0)
            self.assert_error(first, "startup_timeout")
            self.assertEqual(first["timing"]["generation_s"], 0.0)
            self.assert_reaped(first["worker_pid"])
            second = service.submit(req())
            self.assert_error(second, "startup_timeout")
            self.assertNotEqual(first["worker_pid"], second["worker_pid"])
            self.assert_reaped(second["worker_pid"])

    def test_startup_failure_no_internal_details(self):
        for factory in (bad_factory, bad_backend_factory):
            with self.subTest(factory=factory.__name__):
                with ServingSupervisor(factory) as service:
                    response = service.submit(req())
                    self.assert_error(response, "startup_failed")
                    self.assertEqual(response["timing"]["generation_s"], 0.0)
                    self.assert_reaped(response["worker_pid"])

    def test_unpicklable_factory_is_startup_failure(self):
        with ServingSupervisor(lambda: FixtureBackend()) as service:
            response = service.submit(req())
            self.assert_error(response, "startup_failed")
            self.assertIsNone(response["worker_pid"])

    def test_context_rejection_keeps_worker(self):
        with ServingSupervisor(make_fixture) as service:
            first = service.submit(req())
            reject = service.submit(req("context"))
            last = service.submit(req())
            self.assert_error(reject, "context_limit")
            self.assertEqual(reject["worker_pid"], first["worker_pid"])
            self.assertEqual(last["worker_pid"], first["worker_pid"])
            self.assertEqual(last["result"]["count"], 3)

    def test_fatal_backend_failure_recovers(self):
        with ServingSupervisor(make_fixture) as service:
            for command in ("crash", "fail", "bad_result", "nonfinite", "oversize", "oversize_envelope"):
                with self.subTest(command=command):
                    failure = service.submit(req(command))
                    self.assert_error(failure, "worker_failed")
                    self.assert_reaped(failure["worker_pid"])
                    recovery = service.submit(req())
                    self.assertEqual(recovery["status"], "ok")
                    self.assertNotEqual(recovery["worker_pid"], failure["worker_pid"])
                    self.assertEqual(recovery["result"]["count"], 1)

    def test_bounded_fifo_queue_and_admission_rejection(self):
        with ServingSupervisor(make_fixture, max_pending=1) as service:
            first = service.submit(req())
            with ThreadPoolExecutor(max_workers=2) as pool:
                active = pool.submit(service.submit, req("slow", "active"))
                wait_until(lambda: service.snapshot()["active"] and
                           service.snapshot()["pending"] == 0)
                queued = pool.submit(service.submit, req("hello", "queued"))
                wait_until(lambda: service.snapshot()["pending"] == 1)
                rejected = service.submit(req("hello", "over"))
                self.assert_error(rejected, "queue_full", "over")
                self.assertIsNone(rejected["worker_pid"])
                self.assertEqual(rejected["timing"]["generation_s"], 0)
                a, b = active.result(10), queued.result(10)
            self.assertEqual(a["status"], "ok")
            self.assertEqual(b["status"], "ok")
            self.assertEqual(a["result"]["count"], 2)
            self.assertEqual(b["result"]["count"], 3)
            self.assertEqual(a["worker_pid"], first["worker_pid"])
            self.assertEqual(b["worker_pid"], first["worker_pid"])
            self.assertGreater(b["timing"]["queue_s"], 0.25)

    def test_close_rejects_queued_and_reaps_active_worker(self):
        service = ServingSupervisor(make_fixture, max_pending=1)
        try:
            first = service.submit(req())
            with ThreadPoolExecutor(max_workers=2) as pool:
                active = pool.submit(service.submit, req("slow", "active"))
                wait_until(lambda: service.snapshot()["active"] and
                           service.snapshot()["pending"] == 0)
                queued = pool.submit(service.submit, req("hello", "queued"))
                wait_until(lambda: service.snapshot()["pending"] == 1)
                service.close()
                self.assert_error(queued.result(5), "service_closed", "queued")
                self.assertEqual(active.result(5)["status"], "ok")
            self.assert_reaped(first["worker_pid"])
            self.assert_error(service.submit(req()), "service_closed")
        finally:
            service.close()

    def test_concurrent_submissions_single_worker(self):
        with ServingSupervisor(make_fixture, max_pending=16) as service:
            def submit(i):
                return service.submit(req("hello", f"r{i}"))
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(submit, range(12)))
            self.assertTrue(all(r["status"] == "ok" for r in results))
            self.assertEqual(len({r["worker_pid"] for r in results}), 1)
            self.assertEqual({r["result"]["count"] for r in results}, set(range(1, 13)))
            self.assertEqual({r["request_id"] for r in results}, {f"r{i}" for i in range(12)})

    def test_validate_supervisor_config_and_submit_type(self):
        for kwargs in ({"max_pending": True}, {"max_pending": 0},
                       {"max_pending": 65}, {"startup_timeout_s": True},
                       {"startup_timeout_s": float("inf")}, {"startup_timeout_s": -1},
                       {"generation_timeout_s": float("nan")}, {"generation_timeout_s": 301},
                       {"factory_args": []}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ServingSupervisor(make_fixture, **kwargs)
        with ServingSupervisor(make_fixture) as service:
            with self.assertRaises(TypeError):
                service.submit({"prompt": "no"})
            self.assertFalse(service.snapshot()["active"])

    def test_no_ipc_or_dispatch_threads_after_close(self):
        baseline = {t.ident for t in threading.enumerate()}
        with ServingSupervisor(make_fixture) as service:
            service.submit(req())
        self.assertFalse(any(t.ident not in baseline and
                             t.name in ("ch36-dispatcher", "ch36-ipc")
                             for t in threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
