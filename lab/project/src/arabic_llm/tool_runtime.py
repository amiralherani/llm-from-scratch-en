"""CH35: a closed JSON protocol and a local tool executor with no outside permissions.

The generated text is untrusted data; we do not turn it into code or a dynamic function name.
The host alone builds the policy. This is not a general sandbox for Python functions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Literal, Mapping
import unicodedata


VERSION = 1
MAX_INPUT_BYTES = 1024
MAX_DEPTH = 2
MAX_ANSWER_BYTES = 256
MAX_OPERAND = 10_000
TOOL_NAMES = frozenset(("add", "mul", "lookup"))
# fixed synthetic teaching data; no files, network or secrets.
LOOKUP_TABLE = MappingProxyType({"red": "#ff0000", "blue": "#0000ff"})


ERROR_CODES = frozenset((
    "utf8", "size", "control", "depth", "json", "duplicate_key", "nonfinite",
    "number", "schema", "version", "unknown_tool", "args", "denied",
))


class ProtocolError(ValueError):
    """An error shown to the host with a fixed code; it does not return the untrusted text."""
    def __init__(self, code: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError("unknown protocol error code")
        self.code = code
        super().__init__(code)


def _bad(code: str) -> None:
    raise ProtocolError(code)


def _utf8_len(value: str) -> int:
    try:
        return len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise ProtocolError("utf8") from None


def _unsafe_char(char: str) -> bool:
    # no hidden control/format characters, surrogates or unassigned characters,
    # and no Unicode line/paragraph separators. Natural Arabic and its vowel marks are valid.
    return unicodedata.category(char) in (
        "Cc", "Cf", "Cs", "Cn", "Zl", "Zp",
    )


def _check_string(value: str) -> None:
    _utf8_len(value)
    if any(_unsafe_char(c) for c in value):
        _bad("control")


def _check_shape(text: str) -> None:
    """We limit the depth before json.loads, respecting strings and escapes."""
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
            # raw characters in the string itself are not accepted.
            elif _unsafe_char(c):
                _bad("control")
        elif c == '"':
            in_string = True
        elif c in "{[":
            depth += 1
            if depth > MAX_DEPTH:
                _bad("depth")
        elif c in "}]":
            depth -= 1
            if depth < 0:
                _bad("json")
        elif _unsafe_char(c) and c not in "\t\r\n":
            # the three spaces are legal JSON whitespace outside a string.
            _bad("control")
    # we do not try to fix malformed JSON: the parser settles the matching of brackets/quotes.


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, val in pairs:
        _check_string(key)
        if key in result:
            _bad("duplicate_key")
        result[key] = val
    return result


def _parse_constant(_: str) -> object:
    _bad("nonfinite")


def _parse_float(_: str) -> object:
    _bad("number")


def _parse_int(value: str) -> int:
    # a reasonable limit for the allowed expressions (the sign + five digits).
    if len(value.lstrip("-")) > 5:
        _bad("number")
    return int(value)


def _check_decoded(value: object) -> None:
    """Check the JSON texts after unescaping, including the values in rejected fields."""
    if type(value) is str:
        _check_string(value)
    elif type(value) is list:
        for element in value:
            _check_decoded(element)
    elif type(value) is dict:
        for element in value.values():
            _check_decoded(element)


def _validate_tool(tool: object) -> None:
    if type(tool) is not str or tool not in TOOL_NAMES:
        _bad("unknown_tool")


def _validate_args(tool: str, args: object) -> None:
    # only a real dict or a proxy generated in Call; no dynamic mapping.
    if type(args) not in (dict, MappingProxyType):
        _bad("args")
    if tool in ("add", "mul"):
        if set(args) != {"a", "b"}:
            _bad("args")
        if any(type(args[k]) is not int or abs(args[k]) > MAX_OPERAND
               for k in ("a", "b")):
            _bad("args")
    elif tool == "lookup":
        if set(args) != {"key"}:
            _bad("args")
        if type(args["key"]) is not str or args["key"] not in LOOKUP_TABLE:
            _bad("args")
    else:
        _bad("unknown_tool")


def _validate_answer(answer: object) -> None:
    if type(answer) is not str:
        _bad("schema")
    # the length in characters is a lower bound for the UTF-8 length, before allocating the byte array.
    if len(answer) > MAX_ANSWER_BYTES or _utf8_len(answer) > MAX_ANSWER_BYTES:
        _bad("size")
    _check_string(answer)
    if not answer.strip():
        _bad("schema")


@dataclass(frozen=True, slots=True)
class Call:
    tool: str
    args: Mapping

    def __post_init__(self) -> None:
        _validate_tool(self.tool)
        _validate_args(self.tool, self.args)
        # an independent copy that cannot be mutated after the check (all values scalar).
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

    @property
    def type(self) -> Literal["call"]:
        return "call"

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": self.type, "tool": self.tool,
                "args": dict(self.args)}


@dataclass(frozen=True, slots=True)
class Final:
    answer: str

    def __post_init__(self) -> None:
        _validate_answer(self.answer)

    @property
    def type(self) -> Literal["final"]:
        return "final"

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": self.type, "answer": self.answer}


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """The session's capabilities are set by the host alone, and are not drawn from the model's text."""
    allowed_tools: frozenset[str]

    def __post_init__(self) -> None:
        names = self.allowed_tools
        if type(names) not in (frozenset, set, tuple, list):
            _bad("schema")
        for name in names:
            _validate_tool(name)
        object.__setattr__(self, "allowed_tools", frozenset(names))


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool: str
    value: int | str

    def __post_init__(self) -> None:
        _validate_tool(self.tool)
        if self.tool in ("add", "mul"):
            limit = (MAX_OPERAND * 2 if self.tool == "add"
                     else MAX_OPERAND ** 2)
            if type(self.value) is not int or abs(self.value) > limit:
                _bad("args")
        elif type(self.value) is not str or self.value not in LOOKUP_TABLE.values():
            _bad("args")

    def to_dict(self) -> dict:
        return {"v": VERSION, "type": "result", "tool": self.tool,
                "value": self.value}


def parse_envelope(text: str) -> Call | Final:
    """One JSON message; separating the error taxonomy from the untrusted text."""
    if type(text) is not str:
        _bad("schema")
    if len(text) > MAX_INPUT_BYTES or _utf8_len(text) > MAX_INPUT_BYTES:
        _bad("size")
    _check_shape(text)
    try:
        obj = json.loads(text, object_pairs_hook=_pairs,
                         parse_constant=_parse_constant, parse_float=_parse_float,
                         parse_int=_parse_int)
    except (json.JSONDecodeError, RecursionError):
        raise ProtocolError("json") from None
    _check_decoded(obj)
    if type(obj) is not dict:
        _bad("schema")
    if type(obj.get("v")) is not int or obj["v"] != VERSION:
        _bad("version")
    kind = obj.get("type")
    if kind == "call":
        if set(obj) != {"v", "type", "tool", "args"}:
            _bad("schema")
        _validate_tool(obj["tool"])
        _validate_args(obj["tool"], obj["args"])
        return Call(obj["tool"], obj["args"])
    if kind == "final":
        if set(obj) != {"v", "type", "answer"}:
            _bad("schema")
        return Final(obj["answer"])
    _bad("schema")


def execute_call(call: Call, policy: ToolPolicy) -> ToolResult:
    """A static dispatcher for the three tools; no eval/exec/getattr or code supplied by a model."""
    if type(call) is not Call or type(policy) is not ToolPolicy:
        _bad("schema")
    _validate_tool(call.tool)
    _validate_args(call.tool, call.args)
    if call.tool not in policy.allowed_tools:
        _bad("denied")
    if call.tool == "add":
        return ToolResult(call.tool, call.args["a"] + call.args["b"])
    if call.tool == "mul":
        return ToolResult(call.tool, call.args["a"] * call.args["b"])
    if call.tool == "lookup":
        return ToolResult(call.tool, LOOKUP_TABLE[call.args["key"]])
    _bad("unknown_tool")


def canonical_json(data: object) -> str:
    """A local, reproducible canonical encoding; it does not claim to implement RFC 8785."""
    output = json.dumps(data, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False)
    _utf8_len(output)
    return output


def tool_result_json(result: ToolResult) -> str:
    if type(result) is not ToolResult:
        _bad("schema")
    return canonical_json(result.to_dict())
