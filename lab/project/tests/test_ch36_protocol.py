"""CH36: wire boundaries and real IPv4 loopback HTTP, with host-only fixture."""
from contextlib import contextmanager
import dataclasses
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import unittest

from arabic_llm.serving_protocol import (
    MAX_BODY_BYTES, MAX_PROMPT_BYTES, MAX_RESPONSE_BYTES, MAX_NEW_TOKENS,
    ServingRequest, ProtocolError, parse_request, encode_response,
    error_response, validate_worker_response,
)
from arabic_llm.serving_http import LocalServingHTTPServer, MAX_HEADER_BYTES


def wire(**kwargs):
    request = dict(version=1, request_id="test-1", prompt="\u0645\u0631\u062d\u0628\u064b\u0627\nhello", max_new_tokens=8)
    request.update(kwargs)
    return json.dumps(request, ensure_ascii=True).encode("utf8")


def fixture_response(req, **kwargs):
    obj = dict(version=1, request_id=req.request_id, status="ok",
               result={"generated_tokens": 1, "text": "\u0646\u0635"},
               timing={"queue_s": 0.1, "startup_s": 0.2, "generation_s": 0.3},
               worker_pid=12345)
    obj.update(kwargs)
    return obj


class ServingProtocolTests(unittest.TestCase):
    def reject(self, data, code):
        with self.assertRaises(ProtocolError) as cm:
            parse_request(data)
        self.assertEqual(cm.exception.code, code)
        self.assertEqual(str(cm.exception), code)

    def test_round_trip_bilingual(self):
        req = parse_request(wire())
        self.assertEqual(req, ServingRequest("test-1", "\u0645\u0631\u062d\u0628\u064b\u0627\nhello", 8))
        self.assertEqual(parse_request(encode_response(req.to_dict())), req)

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            parse_request(wire()).prompt = "other"

    def test_exact_body_boundary(self):
        data = wire()
        exact = data + b" " * (MAX_BODY_BYTES-len(data))
        self.assertEqual(parse_request(exact), parse_request(data))
        self.reject(exact + b" ", "size")

    def test_exact_prompt_byte_boundary(self):
        req = ServingRequest("id", "\u0633" * (MAX_PROMPT_BYTES//2), 1)
        self.assertEqual(parse_request(encode_response(req.to_dict())), req)
        with self.assertRaises(ProtocolError) as cm:
            ServingRequest("id", req.prompt + "x", 1)
        self.assertEqual(cm.exception.code, "size")

    def test_valid_multiline_and_escaped_braces(self):
        txt = 'line\n\t"{{[[[[]]]]}"\\\r'
        self.assertEqual(parse_request(wire(prompt=txt)).prompt, txt)

    def test_utf8(self):
        self.reject(b"\xff", "utf8")
        self.reject(wire(prompt="\ud800"), "utf8")

    def test_control(self):
        for invalid in ("x\0y", "\x7f", "a\x01"):
            with self.subTest(invalid=invalid):
                self.reject(wire(prompt=invalid), "control")

    def test_version_exact_integer(self):
        for version in (2, True, None, "1"):
            with self.subTest(version=version):
                self.reject(wire(version=version), "version")
        self.reject(wire(version=1.0), "number")

    def test_duplicate_key(self):
        self.reject(wire()[:-1] + b',"prompt":"other"}', "duplicate_key")
        self.reject(wire()[:-1] + b',"\\u0070rompt":"other"}', "duplicate_key")

    def test_invalid_numerics(self):
        for value in (b"8.0", b"1e2", b"NaN", b"Infinity", b"1234567"):
            with self.subTest(value=value):
                self.reject(wire().replace(b'"max_new_tokens": 8',
                                           b'"max_new_tokens": ' + value), "number")

    def test_unexpected_fields(self):
        for kwargs in ({"timeout_ms": 1}, {"tools": []}, {"model": "other"}):
            with self.subTest(kwargs=kwargs):
                self.reject(wire(**kwargs), "depth" if "tools" in kwargs else "schema")
        self.reject(b'{"version":1,"request_id":"test","prompt":"x"}', "schema")

    def test_flat_object_requirement(self):
        self.reject(wire(prompt={"nested": "x"}), "depth")
        self.reject(b'["a","b"]', "schema")
        self.reject(b'{"prompt":' + b'['*400 + b'0'+b']'*400+b'}', "depth")

    def test_id_constraints(self):
        for value in ("", "\u0623", "bad id", "../id", "-id", "a"*65, 123):
            with self.subTest(value=value):
                self.reject(wire(request_id=value), "request_id")
        self.assertEqual(parse_request(wire(request_id="1"+"a"*63)).request_id, "1"+"a"*63)

    def test_prompt_type_and_empty(self):
        for value in ("", " \t\n", None, True, 42):
            with self.subTest(value=value):
                self.reject(wire(prompt=value), "schema")

    def test_token_limit(self):
        for bad in (0, -1, MAX_NEW_TOKENS+1, True, "8", None):
            with self.subTest(value=bad):
                self.reject(wire(max_new_tokens=bad), "token_limit")
        self.assertEqual(parse_request(wire(max_new_tokens=MAX_NEW_TOKENS)).max_new_tokens,
                         MAX_NEW_TOKENS)

    def test_malformed_or_multiple(self):
        for data in (b"", b"{", wire()+wire(), b'{"bad":}'):
            with self.subTest(data=data):
                self.reject(data, "json")
        self.reject("not bytes", "schema")

    def test_error_is_fixed(self):
        obj = error_response("request_id", "invalid secret!")
        self.assertIsNone(obj["request_id"])
        self.assertTrue(all(t is None for t in obj["timing"].values()))
        self.assertNotIn("secret", encode_response(obj).decode())

    def test_worker_envelope(self):
        req = parse_request(wire())
        validate_worker_response(fixture_response(req), req.request_id)
        for fields in ({"version": True}, {"request_id": "wrong"}, {"status": "other"},
                       {"worker_pid": True}, {"timing": {}}, {"result": [1]},
                       {"extra": "bad"}):
            with self.subTest(fields=fields), self.assertRaises(ProtocolError):
                validate_worker_response(fixture_response(req, **fields), req.request_id)

    def test_response_size_and_nonfinite(self):
        for obj in ({"large": "x"*MAX_RESPONSE_BYTES}, {"n": float("nan")},
                    {"bad": "\ud800"}, ["array"]):
            with self.subTest(type=type(obj).__name__), self.assertRaises(ProtocolError) as cm:
                encode_response(obj)
            self.assertEqual(cm.exception.code, "response_limit")

    def test_cli_rejects_before_loading(self):
        root = Path(__file__).resolve().parents[1]
        run = subprocess.run([sys.executable, str(root/"scripts/serve_ch36.py"), "generate"],
                             input=b'{"invalid":"very secret"}', cwd=root,
                             capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertEqual(json.loads(run.stdout)["error"]["code"], "schema")
        self.assertNotIn(b"very secret", run.stdout+run.stderr)


@contextmanager
def running(submit=fixture_response, **kwargs):
    with LocalServingHTTPServer(submit, port=0, **kwargs) as server:
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join(2)
            if thread.is_alive():
                raise AssertionError("HTTP listener thread failed to stop")


def post(port, body=None, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        h = {"Content-Type": "application/json", **headers}
        conn.request("POST", "/v1/generate", body=wire() if body is None else body, headers=h)
        rsp = conn.getresponse()
        return rsp.status, json.loads(rsp.read()), dict(rsp.getheaders())
    finally:
        conn.close()


def raw_http(port, data):
    with socket.create_connection(("127.0.0.1", port), timeout=2) as sock:
        sock.sendall(data)
        return read_raw(sock)


def read_raw(sock):
    chunks = []
    while True:
        try:
            chunk = sock.recv(4096)
        except ConnectionResetError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    raw = b"".join(chunks)
    head, body = raw.split(b"\r\n\r\n", 1)
    return int(head.split(b" ")[1]), json.loads(body)


def raw_head(port, extra=b"", *, method=b"POST", path=b"/v1/generate"):
    return (method + b" " + path + b" HTTP/1.1\r\nHost: 127.0.0.1:" +
            str(port).encode() + b"\r\n" + extra + b"\r\n")


class LoopbackHTTPTests(unittest.TestCase):
    def test_valid_post_and_response_headers(self):
        with running() as port:
            status, obj, headers = post(port)
        self.assertEqual(status, 200)
        self.assertEqual(obj, fixture_response(parse_request(wire())))
        self.assertEqual(headers["Connection"], "close")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["Content-Type"], "application/json; charset=utf-8")

    def test_liveness_without_model(self):
        def never(_req):
            self.fail("health endpoint should not call worker")
        with running(never) as port:
            status, obj = raw_http(port, raw_head(port, method=b"GET", path=b"/healthz"))
        self.assertEqual((status, obj), (200, {"version": 1, "status": "listening"}))

    def test_context_worker_status(self):
        def reject(req):
            obj = fixture_response(req)
            del obj["result"]
            obj.update(status="error", error={"code": "context_limit", "message": "context"})
            return obj
        with running(reject) as port:
            status, obj, _headers = post(port)
        self.assertEqual((status, obj["error"]["code"]), (422, "context_limit"))

    def test_invalid_request_never_submits(self):
        calls = []
        with running(lambda req: calls.append(req)) as port:
            status, obj, _headers = post(port, b'{"bad":"secret"}')
        self.assertEqual((status, obj["error"]["code"], calls), (400, "schema", []))
        self.assertNotIn("secret", repr(obj))

    def test_wrong_host(self):
        with running() as port:
            status, obj, _headers = post(port, Host="evil.test")
        self.assertEqual((status, obj["error"]["code"]), (400, "host"))

    def test_browser_origin_rejected(self):
        with running() as port:
            status, obj, _headers = post(port, Origin="https://bad.test")
        self.assertEqual((status, obj["error"]["code"]), (403, "origin"))

    def test_media_type_rejected(self):
        with running() as port:
            status, obj, _headers = post(port, **{"Content-Type": "text/plain"})
        self.assertEqual((status, obj["error"]["code"]), (415, "media_type"))

    def test_duplicate_header_and_fold(self):
        with running() as port:
            for hdr in (b"Content-Length: 0\r\ncontent-length: 1\r\n",
                        b"X-A: a\r\n b\r\n", b"Bad : a\r\n"):
                status, obj = raw_http(port, raw_head(port, hdr))
                self.assertEqual((status, obj["error"]["code"]), (400, "http"))

    def test_unsupported_http_framing(self):
        with running() as port:
            for hdr in (b"Transfer-Encoding: chunked\r\n", b"Content-Encoding: gzip\r\n"):
                status, obj = raw_http(port, raw_head(port, hdr))
                self.assertEqual((status, obj["error"]["code"]),
                                 (400, "unsupported_encoding"))
            status, obj = raw_http(port, raw_head(port, b"Expect: 100-continue\r\n"))
            self.assertEqual((status, obj["error"]["code"]), (417, "expect"))

    def test_content_length_required_and_bounded(self):
        with running() as port:
            for hdr in (b"", b"Content-Length: -1\r\n", b"Content-Length: 01\r\n"):
                status, obj = raw_http(port, raw_head(port, hdr))
                self.assertEqual((status, obj["error"]["code"]), (411, "content_length"))
            status, obj = raw_http(port, raw_head(port, b"Content-Length: 99999\r\n"))
            self.assertEqual((status, obj["error"]["code"]), (413, "size"))

    def test_header_limits(self):
        with running() as port:
            status, obj = raw_http(port, raw_head(port, b"X-A: "+b"a"*MAX_HEADER_BYTES+b"\r\n"))
            self.assertEqual((status, obj["error"]["code"]), (431, "header_size"))
            headers = b"".join(f"X-{i}: a\r\n".encode() for i in range(33))
            status, obj = raw_http(port, raw_head(port, headers))
            self.assertEqual((status, obj["error"]["code"]), (431, "header_size"))

    def test_route_and_method(self):
        with running() as port:
            status, obj = raw_http(port, raw_head(port, path=b"/v1/other"))
            self.assertEqual((status, obj["error"]["code"]), (404, "route"))
            status, obj = raw_http(port, raw_head(port, method=b"DELETE"))
            self.assertEqual((status, obj["error"]["code"]), (405, "method"))

    def test_read_deadline_after_partial_body(self):
        with running(read_timeout_s=0.15) as port:
            with socket.create_connection(("127.0.0.1", port), timeout=2) as sock:
                started = time.monotonic()
                sock.sendall(raw_head(port, b"Content-Length: 10\r\nContent-Type: application/json\r\n")
                             + b"{")
                status, obj = read_raw(sock)
                elapsed = time.monotonic() - started
            self.assertEqual((status, obj["error"]["code"]), (408, "read_timeout"))
            self.assertLess(elapsed, 1.5)

    def test_bounded_handlers_and_recovery(self):
        entered, release = threading.Event(), threading.Event()
        results = []
        def held(req):
            entered.set()
            if not release.wait(2):
                raise RuntimeError("fixture did not release")
            return fixture_response(req)
        with running(held, max_handlers=1) as port:
            thread = threading.Thread(target=lambda: results.append(post(port)))
            thread.start()
            try:
                self.assertTrue(entered.wait(1))
                status, obj = raw_http(port, raw_head(port, method=b"GET", path=b"/healthz"))
                self.assertEqual((status, obj["error"]["code"]), (503, "connection_limit"))
            finally:
                release.set()
                thread.join(3)
            self.assertEqual(results[0][0], 200)
            for _ in range(20):
                status, obj = raw_http(port, raw_head(port, method=b"GET", path=b"/healthz"))
                if status == 200:
                    break
                time.sleep(0.01)
            self.assertEqual(status, 200)

    def test_fixed_backend_exception(self):
        def bad(_req):
            raise OSError("internal secret")
        with running(bad) as port:
            status, obj, _headers = post(port)
        self.assertEqual((status, obj["error"]["code"]), (500, "worker_failed"))
        self.assertNotIn("secret", repr(obj))

    def test_invalid_worker_envelope(self):
        with running(lambda req: fixture_response(req, request_id="wrong")) as port:
            status, obj, _headers = post(port)
        self.assertEqual((status, obj["error"]["code"], obj["request_id"]),
                         (500, "response_limit", "test-1"))

    def test_oversized_worker_response(self):
        with running(lambda req: fixture_response(req, result={"big":"x"*MAX_RESPONSE_BYTES})) as port:
            status, obj, _headers = post(port)
        self.assertEqual((status, obj["error"]["code"]), (500, "response_limit"))

    def test_bind_and_limits(self):
        for kwargs in ({"host": "0.0.0.0"}, {"host": "::1"}, {"host": "localhost"},
                       {"max_handlers": 0}, {"max_handlers": True},
                       {"port": -1}, {"read_timeout_s": float("inf")},
                       {"write_timeout_s": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LocalServingHTTPServer(fixture_response, **kwargs)


if __name__ == "__main__":
    unittest.main()
