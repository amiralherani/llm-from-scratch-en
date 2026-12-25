"""CH36: a limited local teaching HTTP service; it is not a production server or authentication.

We support only a small part of HTTP/1.0 and HTTP/1.1: one request per connection,
without chunking, compression, streaming, CORS or connection reuse.
"""
from __future__ import annotations

from http import HTTPStatus
import math
import re
import socket
import socketserver
import threading
import time
from typing import Callable

from arabic_llm.serving_protocol import (
    MAX_BODY_BYTES, VERSION, ProtocolError, ServingRequest,
    encode_response, error_response, parse_request, response_http_status,
    validate_worker_response,
)

LOOPBACK = "127.0.0.1"
MAX_HEADER_BYTES = 8192
MAX_HEADER_COUNT = 32
_HEADER_NAME = re.compile(rb"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_LENGTH = re.compile(r"(?:0|[1-9][0-9]{0,8})", re.ASCII)
_MEDIA = re.compile(r"application/json(?:;[ ]*charset=utf-8)?", re.IGNORECASE)


def _receive(sock: socket.socket, size: int, deadline: float) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProtocolError("read_timeout")
    sock.settimeout(remaining)
    try:
        chunk = sock.recv(size)
    except socket.timeout:
        raise ProtocolError("read_timeout") from None
    if not chunk:
        raise ProtocolError("http")
    return chunk


def _read_head(sock: socket.socket, deadline: float) -> tuple[bytes, bytes]:
    """A limited read of the first characters; an absolute deadline prevents endless slow fragmentation."""
    buf = bytearray()
    while True:
        cut = buf.find(b"\r\n\r\n")
        if cut >= 0:
            if cut + 4 > MAX_HEADER_BYTES:
                raise ProtocolError("header_size")
            return bytes(buf[:cut]), bytes(buf[cut + 4:])
        if len(buf) >= MAX_HEADER_BYTES:
            raise ProtocolError("header_size")
        buf.extend(_receive(sock, min(4096, MAX_HEADER_BYTES-len(buf)), deadline))


def _parse_head(head: bytes, port: int) -> tuple[str, str, dict[str, str]]:
    lines = head.split(b"\r\n")
    if len(lines) - 1 > MAX_HEADER_COUNT:
        raise ProtocolError("header_size")
    try:
        method, path, version = lines[0].decode("ascii").split(" ")
    except (UnicodeError, ValueError):
        raise ProtocolError("http") from None
    if (not method or not path or version not in ("HTTP/1.0", "HTTP/1.1") or
            not re.fullmatch(r"[A-Z]+", method) or
            any(ord(c) < 33 or ord(c) > 126 for c in path)):
        raise ProtocolError("http")
    headers = {}
    for line in lines[1:]:
        name, sep, value = line.partition(b":")
        if not sep or not _HEADER_NAME.fullmatch(name):
            raise ProtocolError("http")
        # a value written in visible ASCII or horizontal OWS only.
        if any(c != 9 and not 32 <= c <= 126 for c in value):
            raise ProtocolError("http")
        key = name.decode("ascii").lower()
        if key in headers:
            raise ProtocolError("http")
        headers[key] = value.decode("ascii").strip(" \t")
    expected_hosts = {f"{LOOPBACK}:{port}"}
    if port == 80:
        expected_hosts.add(LOOPBACK)
    if (version == "HTTP/1.1" or "host" in headers) and headers.get("host") not in expected_hosts:
        raise ProtocolError("host")
    if "origin" in headers:
        raise ProtocolError("origin")
    if "transfer-encoding" in headers or "content-encoding" in headers:
        raise ProtocolError("unsupported_encoding")
    if "expect" in headers:
        raise ProtocolError("expect")
    return method, path, headers


def _read_body(sock: socket.socket, headers: dict[str, str], pending: bytes,
               deadline: float) -> bytes:
    raw_len = headers.get("content-length", "")
    if not _LENGTH.fullmatch(raw_len):
        raise ProtocolError("content_length")
    length = int(raw_len)
    if length > MAX_BODY_BYTES:
        raise ProtocolError("size")
    if not _MEDIA.fullmatch(headers.get("content-type", "")):
        raise ProtocolError("media_type")
    if len(pending) > length:
        raise ProtocolError("http")
    body = bytearray(pending)
    while len(body) < length:
        body.extend(_receive(sock, length-len(body), deadline))
    return bytes(body)


def _send(sock: socket.socket, status: int, response: dict, timeout_s: float) -> None:
    # the reply's error also includes a small fixed size.
    try:
        body = encode_response(response)
    except ProtocolError:
        status = 500
        body = encode_response(error_response("response_limit", response.get("request_id")))
    allow = "Allow: GET, POST\r\n" if status == 405 else ""
    head = (
        f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        f"{allow}Connection: close\r\n\r\n"
    ).encode("ascii")
    sock.settimeout(timeout_s)
    try:
        sock.sendall(head + body)
    except OSError:
        # a client disconnect prints neither the request text nor a traceback.
        pass


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server = self.server
        request_id = None
        deadline = time.monotonic() + server.read_timeout_s
        try:
            head, pending = _read_head(self.request, deadline)
            method, path, headers = _parse_head(head, server.server_address[1])
            if method not in ("GET", "POST"):
                raise ProtocolError("method")
            if method == "GET" and path == "/healthz":
                if pending or headers.get("content-length", "0") != "0":
                    raise ProtocolError("http")
                # liveness only; it does not claim the worker is ready or the model loaded.
                _send(self.request, 200, {"version": VERSION, "status": "listening"},
                      server.write_timeout_s)
                return
            if path != "/v1/generate":
                raise ProtocolError("route")
            if method != "POST":
                raise ProtocolError("method")
            request = parse_request(_read_body(self.request, headers, pending, deadline))
            request_id = request.request_id
            try:
                response = server.submit(request)
            except Exception:
                raise ProtocolError("worker_failed") from None
            # the wrapper itself is fixed in both the CLI and HTTP paths.
            validate_worker_response(response, request_id)
            status = response_http_status(response)
        except ProtocolError as ex:
            response = error_response(ex.code, request_id)
            status = response_http_status(response)
        except OSError:
            return
        except Exception:
            response = error_response("worker_failed", request_id)
            status = 500
        _send(self.request, status, response, server.write_timeout_s)


class LocalServingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """A strict maximum on the number of accepted connection handlers; the worker's queue is independent of it."""
    allow_reuse_address = True
    daemon_threads = False
    block_on_close = True
    request_queue_size = 8

    def __init__(self, submit: Callable[[ServingRequest], dict], *,
                 host: str = LOOPBACK, port: int = 8765, max_handlers: int = 8,
                 read_timeout_s: float = 3.0, write_timeout_s: float = 1.0) -> None:
        if host != LOOPBACK:
            raise ValueError("CH36 only listens on 127.0.0.1")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("invalid port")
        if type(max_handlers) is not int or not 1 <= max_handlers <= 32:
            raise ValueError("max_handlers must be in 1..32")
        for value in (read_timeout_s, write_timeout_s):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 30:
                raise ValueError("I/O timeout must be finite and in (0,30]")
        self.submit = submit
        self.read_timeout_s = float(read_timeout_s)
        self.write_timeout_s = float(write_timeout_s)
        self._slots = threading.BoundedSemaphore(max_handlers)
        super().__init__((host, port), _Handler)

    def process_request(self, request: socket.socket, client_address: tuple) -> None:
        # we create no extra thread when the slots run out.
        if not self._slots.acquire(blocking=False):
            try:
                _send(request, 503, error_response("connection_limit"),
                      min(self.write_timeout_s, 0.1))
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: socket.socket, client_address: tuple) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request: socket.socket, client_address: tuple) -> None:
        # refraining from logging inputs/secrets or a traceback through a teaching server;
        # this is not a production observability mechanism.
        pass
