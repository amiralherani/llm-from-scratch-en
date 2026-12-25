"""CH36: a protocol for a local text generation request, closed and versioned."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import unicodedata

VERSION = 1
MAX_BODY_BYTES = 8192
MAX_PROMPT_BYTES = 4096
MAX_NEW_TOKENS = 64
MAX_RESPONSE_BYTES = 65536
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
_FIELDS = frozenset(("version", "request_id", "prompt", "max_new_tokens"))

# the messages are fixed; we do not return the text of a rejected input or the details of exceptions.
ERROR_MESSAGES = {
    "size": "Request body or prompt exceeds its byte limit.",
    "utf8": "Request is not valid UTF-8.",
    "control": "Prompt contains an unsupported control character.",
    "depth": "Request JSON must be a flat object.",
    "json": "Malformed JSON.",
    "duplicate_key": "Duplicate JSON key.",
    "number": "Only bounded integer fields are accepted.",
    "schema": "Invalid request fields.",
    "version": "Unsupported request version.",
    "request_id": "Invalid request ID.",
    "token_limit": "Invalid maximum generated token count.",
    "http": "Malformed HTTP request.",
    "header_size": "HTTP headers exceed their byte limit.",
    "host": "Request Host must match the loopback listener.",
    "origin": "Browser-origin requests are not supported.",
    "media_type": "Use application/json with UTF-8.",
    "content_length": "A valid Content-Length is required.",
    "unsupported_encoding": "Transfer or content encoding is not supported.",
    "expect": "Expect is not supported.",
    "method": "Unsupported HTTP method.",
    "route": "Unknown route.",
    "read_timeout": "Request read deadline expired.",
    "connection_limit": "Local connection limit reached.",
    "response_limit": "Response is invalid or too large.",
    "worker_failed": "Local serving worker failed.",
}
ERROR_HTTP_STATUS = {
    "size": 413, "header_size": 431, "host": 400, "origin": 403,
    "media_type": 415, "content_length": 411, "unsupported_encoding": 400,
    "expect": 417, "method": 405, "route": 404, "read_timeout": 408,
    "connection_limit": 503, "response_limit": 500, "worker_failed": 500,
    "queue_full": 429, "startup_timeout": 503, "startup_failed": 503,
    "generation_timeout": 504, "service_closed": 503, "context_limit": 422,
}


class ProtocolError(ValueError):
    """A safe code independent of the input's details."""
    def __init__(self, code: str) -> None:
        if code not in ERROR_MESSAGES:
            raise ValueError("unknown protocol error code")
        self.code = code
        super().__init__(code)


def _fail(code: str) -> None:
    raise ProtocolError(code)


def _valid_id(value: object) -> bool:
    return type(value) is str and _REQUEST_ID.fullmatch(value) is not None


def _check_prompt(prompt: object) -> None:
    if type(prompt) is not str or not prompt.strip():
        _fail("schema")
    if len(prompt) > MAX_PROMPT_BYTES:
        _fail("size")
    try:
        size = len(prompt.encode("utf-8", errors="strict"))
    except UnicodeError:
        _fail("utf8")
    if size > MAX_PROMPT_BYTES:
        _fail("size")
    # we support multi-line text, and reject the remaining control characters.
    if any(unicodedata.category(c) == "Cc" and c not in "\n\r\t"
           for c in prompt):
        _fail("control")


@dataclass(frozen=True, slots=True)
class ServingRequest:
    request_id: str
    prompt: str
    max_new_tokens: int
    version: int = VERSION

    def __post_init__(self) -> None:
        # bool is not an integer in the protocol contract.
        if type(self.version) is not int or self.version != VERSION:
            _fail("version")
        if not _valid_id(self.request_id):
            _fail("request_id")
        _check_prompt(self.prompt)
        if (type(self.max_new_tokens) is not int or
                not 1 <= self.max_new_tokens <= MAX_NEW_TOKENS):
            _fail("token_limit")

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "request_id": self.request_id,
            "prompt": self.prompt,
            "max_new_tokens": self.max_new_tokens,
        }


def _check_depth(text: str) -> None:
    """We limit the depth before the JSON parser's recursive call; we ignore brackets inside strings."""
    depth = 0
    in_string = escaped = False
    for c in text:
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in "{[":
            depth += 1
            if depth > 1:
                _fail("depth")
        elif c in "}]":
            depth -= 1
    # json.loads settles the full syntax and the bracket matching.


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_key")
        result[key] = value
    return result


def _int(text: str) -> int:
    if len(text.lstrip("-")) > 6:
        _fail("number")
    return int(text)


def _noninteger(_: str) -> None:
    _fail("number")


def parse_request(raw: bytes) -> ServingRequest:
    """One JSON input with a byte limit, set fields, and no non-integer numeric values."""
    if type(raw) is not bytes:
        _fail("schema")
    if len(raw) > MAX_BODY_BYTES:
        _fail("size")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError:
        _fail("utf8")
    _check_depth(text)
    try:
        obj = json.loads(text, object_pairs_hook=_pairs, parse_int=_int,
                         parse_float=_noninteger, parse_constant=_noninteger)
    except json.JSONDecodeError:
        _fail("json")
    if type(obj) is not dict or set(obj) != _FIELDS:
        _fail("schema")
    # check UTF-8 after unescaping the text values of the known fields.
    return ServingRequest(**obj)


def error_response(code: str, request_id: str | None = None) -> dict:
    """A rejection reply before entering the work queue; times not applied are null, not zero."""
    return {
        "version": VERSION,
        "request_id": request_id if _valid_id(request_id) else None,
        "status": "error",
        "error": {"code": code, "message": ERROR_MESSAGES[code]},
        "timing": {"queue_s": None, "startup_s": None, "generation_s": None},
        "worker_pid": None,
    }


def validate_worker_response(response: object, request_id: str) -> None:
    """The wrapper's contract only; the content of result is set by the host's trusted backend."""
    fields = {"version", "request_id", "status", "timing", "worker_pid"}
    if (type(response) is not dict or type(response.get("version")) is not int or
            response["version"] != VERSION or response.get("request_id") != request_id):
        _fail("response_limit")
    pid = response.get("worker_pid")
    if pid is not None and (type(pid) is not int or pid < 1):
        _fail("response_limit")
    timing = response.get("timing")
    if type(timing) is not dict or set(timing) != {"queue_s", "startup_s", "generation_s"}:
        _fail("response_limit")
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0
           for t in timing.values()):
        _fail("response_limit")
    if response.get("status") == "ok":
        if set(response) != fields | {"result"} or type(response["result"]) is not dict:
            _fail("response_limit")
    elif response.get("status") == "error":
        if set(response) != fields | {"error"} or type(response["error"]) is not dict:
            _fail("response_limit")
        error = response["error"]
        if (set(error) != {"code", "message"} or type(error["code"]) is not str or
                error["code"] not in ERROR_HTTP_STATUS or type(error["message"]) is not str):
            _fail("response_limit")
    else:
        _fail("response_limit")


def response_http_status(response: dict) -> int:
    if response.get("status") == "ok":
        return 200
    return ERROR_HTTP_STATUS.get(response["error"]["code"], 400)


def encode_response(response: dict) -> bytes:
    """The engineered reply is written as strict JSON; we limit its size before sending it."""
    try:
        if type(response) is not dict:
            raise ValueError("invalid response")
        raw = json.dumps(response, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8", errors="strict")
    except (ValueError, TypeError, UnicodeError, RecursionError):
        _fail("response_limit")
    if len(raw) > MAX_RESPONSE_BYTES:
        _fail("response_limit")
    return raw
