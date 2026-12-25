"""CH35 — golden, boundary and malformed wire tests (stdlib only)."""
import dataclasses
import json
import random
import unittest

from arabic_llm.tool_runtime import (
    Call, Final, ToolPolicy, ToolResult, ProtocolError, ERROR_CODES,
    MAX_INPUT_BYTES, MAX_DEPTH, MAX_ANSWER_BYTES, MAX_OPERAND, LOOKUP_TABLE,
    parse_envelope, execute_call, canonical_json, tool_result_json,
)


def call_wire(tool="add", args=None, **extra):
    return json.dumps({"v": 1, "type": "call", "tool": tool,
                       "args": {"a": 1, "b": 2} if args is None else args,
                       **extra}, ensure_ascii=False)


def final_wire(answer="\u0646\u062a\u064a\u062c\u0629"):
    return json.dumps({"v": 1, "type": "final", "answer": answer},
                      ensure_ascii=False)


class ToolWireTests(unittest.TestCase):
    def reject(self, wire, expected):
        with self.assertRaises(ProtocolError) as caught:
            parse_envelope(wire)
        self.assertEqual(caught.exception.code, expected)
        # the matching text, the key or the content's value is not returned inside the exception.
        self.assertEqual(str(caught.exception), expected)
        self.assertIn(expected, ERROR_CODES)

    def test_add_golden(self):
        envelope = parse_envelope(call_wire(args={"a": 19, "b": 23}))
        self.assertIs(type(envelope), Call)
        self.assertEqual(envelope.type, "call")
        self.assertEqual(envelope.to_dict(),
                         {"v": 1, "type": "call", "tool": "add",
                          "args": {"a": 19, "b": 23}})
        result = execute_call(envelope, ToolPolicy({"add"}))
        self.assertEqual(result.to_dict(),
                         {"v": 1, "type": "result", "tool": "add", "value": 42})
        self.assertEqual(tool_result_json(result),
                         '{"tool":"add","type":"result","v":1,"value":42}')

    def test_multiply_golden(self):
        env = parse_envelope(call_wire("mul", {"a": -13, "b": 7}))
        self.assertEqual(execute_call(env, ToolPolicy(("mul",))).value, -91)

    def test_lookup_golden(self):
        for key, expected in (("red", "#ff0000"), ("blue", "#0000ff")):
            with self.subTest(key=key):
                env = parse_envelope(call_wire("lookup", {"key": key}))
                self.assertEqual(execute_call(env, ToolPolicy(["lookup"])).value,
                                 expected)

    def test_final_bilingual_and_canonical(self):
        answer = "\u0627\u0644\u0642\u064a\u0645\u0629 42\u061b answer 42"
        env = parse_envelope(final_wire(answer))
        self.assertIs(type(env), Final)
        self.assertEqual(env.type, "final")
        self.assertEqual(env.to_dict(), {"v": 1, "type": "final", "answer": answer})
        self.assertEqual(parse_envelope(canonical_json(env.to_dict())), env)

    def test_escaped_quotes_and_braces_not_nesting(self):
        answer = 'quoted "text" {[[[[]]]]} and backslash \\'
        self.assertEqual(parse_envelope(final_wire(answer)).answer, answer)

    def test_legal_json_whitespace_and_key_order(self):
        env = parse_envelope('\r\n\t {"args": {"b":2, "a":1},\n'
                             '"tool":"add","type":"call","v":1}\t\r ')
        self.assertEqual(env.to_dict(), Call("add", {"a": 1, "b": 2}).to_dict())

    def test_wire_input_size_exact(self):
        base = final_wire("a")
        exact = base + " " * (MAX_INPUT_BYTES - len(base.encode()))
        self.assertEqual(parse_envelope(exact).answer, "a")
        self.reject(exact + " ", "size")

    def test_wire_limit_is_bytes_not_characters(self):
        # the size in characters is below the limit, but the UTF-8 is larger.
        wire = final_wire("\u0634" * 600)
        self.assertLess(len(wire), MAX_INPUT_BYTES)
        self.assertGreater(len(wire.encode()), MAX_INPUT_BYTES)
        self.reject(wire, "size")

    def test_answer_utf8_boundary(self):
        n = MAX_ANSWER_BYTES // 2
        self.assertEqual(parse_envelope(final_wire("\u0634" * n)).answer, "\u0634" * n)
        self.reject(final_wire("\u0634" * n + "a"), "size")

    def test_answer_ascii_boundary(self):
        self.assertEqual(parse_envelope(final_wire("x" * MAX_ANSWER_BYTES)).answer,
                         "x" * MAX_ANSWER_BYTES)
        self.reject(final_wire("x" * (MAX_ANSWER_BYTES+1)), "size")

    def test_blank_answer_not_final(self):
        for answer in ("", " ", "\u00a0", None, 0, False, [], {}):
            with self.subTest(answer=answer):
                self.reject(final_wire(answer), "schema")

    def test_no_code_fences_prefix_suffix_or_trailing_object(self):
        good = final_wire("a")
        for malformed in ("\x60\x60\x60json\n" + good + "\n\x60\x60\x60",
                          "reply: " + good, good + " done", good + good,
                          good + " []", "", "    ", "{", "}", "{}{}"):
            with self.subTest(wire=malformed):
                self.reject(malformed, "json")

    def test_non_string_wire(self):
        for wire in (b"{}", None, 1, {}):
            with self.subTest(wire=wire):
                self.reject(wire, "schema")

    def test_top_level_scalars_and_array(self):
        for wire in ('"hello"', "true", "null", "12", "[]"):
            with self.subTest(wire=wire):
                self.reject(wire, "schema")

    def test_malformed_json(self):
        for wire in (
            "{'v':1}", '{"v":1,}', '{"v":01}', '{"v":+1}',
            '{"v":1 "type":"final"}', '{"v":1,"type":"final","answer":"x}',
            '{"v":1,"type":"final","answer":"\\q"}',
            '{"v":1,"type":"final","answer":"x"]',
        ):
            with self.subTest(wire=wire):
                self.reject(wire, "json")

    def test_version_only_integer_one(self):
        for wire in ("{}", '{"v":true}', '{"v":false}', '{"v":2}', '{"v":"1"}',
                     '{"v":null}', '{"v":[]}', '{"v":{}}'):
            with self.subTest(wire=wire):
                self.reject(wire, "version")

    def test_unknown_envelope_type(self):
        for typ in ("result", "system", "tool", "Call", "", True, [], {}, None):
            with self.subTest(typ=typ):
                self.reject(json.dumps({"v": 1, "type": typ}), "schema")

    def test_missing_and_extra_fields(self):
        for wire in (
            '{"v":1,"type":"call","tool":"add"}',
            call_wire(untrusted="a"), call_wire(tool="mul", policy="all"),
            '{"v":1,"type":"final"}',
            '{"v":1,"type":"final","answer":"ok","tool":"add"}',
            '{"v":1,"type":"final","answer":"ok","args":{}}',
        ):
            with self.subTest(wire=wire):
                self.reject(wire, "schema")

    def test_duplicate_top_key(self):
        self.reject('{"v":1,"v":1,"type":"final","answer":"ok"}', "duplicate_key")

    def test_duplicate_nested_key(self):
        self.reject('{"v":1,"type":"call","tool":"add","args":{"a":1,"a":1,"b":2}}',
                    "duplicate_key")

    def test_duplicate_escaped_key(self):
        self.reject('{"v":1,"type":"final","answer":"ok","\\u0061nswer":"x"}',
                    "duplicate_key")
        self.reject('{"v":1,"type":"call","tool":"add","args":{"a":1,"\\u0061":2,"b":2}}',
                    "duplicate_key")

    def test_nested_depth_rejected_even_in_unknown_fields(self):
        for wire in (
            '{"v":1,"type":"call","tool":"add","args":{"a":[0],"b":2}}',
            '{"v":1,"type":"call","tool":"add","args":{"a":{"x":1},"b":2}}',
            '{"v":1,"type":"final","answer":"ok","extra":[[0]]}',
            "[" * (MAX_DEPTH+1) + "]" * (MAX_DEPTH+1),
            "{" * 100 + "}" * 100,
        ):
            with self.subTest(wire=wire):
                self.reject(wire, "depth")

    def test_nan_and_infinity(self):
        for number in ("NaN", "Infinity", "-Infinity"):
            wire = '{"v":1,"type":"call","tool":"add","args":{"a":' + number + ',"b":2}}'
            with self.subTest(number=number):
                self.reject(wire, "nonfinite")

    def test_floats_exponents_and_big_int(self):
        for number in ("1.0", "1e2", "-0.0", "2E-2", "100000", "-" + "9"*100):
            wire = '{"v":1,"type":"call","tool":"mul","args":{"a":1,"b":' + number + '}}'
            with self.subTest(number=number):
                self.reject(wire, "number")

    def test_arg_integer_exact_not_bool_or_string(self):
        for value in (True, False, None, "2", "+2", "\u0662", "0", "1.0"):
            with self.subTest(value=value):
                self.reject(call_wire(args={"a": value, "b": 1}), "args")

    def test_integer_range_boundary(self):
        for tool, expected in (("add", 2*MAX_OPERAND), ("mul", MAX_OPERAND**2)):
            env = parse_envelope(call_wire(tool, {"a": MAX_OPERAND, "b": MAX_OPERAND}))
            self.assertEqual(execute_call(env, ToolPolicy([tool])).value, expected)
        for num in (MAX_OPERAND+1, -MAX_OPERAND-1):
            self.reject(call_wire(args={"a": num, "b": 1}), "args")

    def test_integer_extra_missing_and_wrong_args_type(self):
        for args in ({}, {"a": 1}, {"a": 1, "b": 2, "extra": 1},
                     {"x": 1, "y": 2}, [], "1 2", False, 0):
            with self.subTest(args=args):
                self.reject(call_wire(args=args), "args")
        self.reject('{"v":1,"type":"call","tool":"add","args":null}', "args")

    def test_unknown_tool_and_similar_spellings(self):
        for tool in ("Add", "add ", " add", "ｍｕｌ", "other", "", True, [], {}, None):
            with self.subTest(tool=tool):
                self.reject(call_wire(tool), "unknown_tool")

    def test_lookup_wrong_keys_and_case(self):
        for args in ({}, {"key": "RED"}, {"key": "green"}, {"key": "rｅd"},
                     {"key": "../toy"}, {"key": 1}, {"key": True},
                     {"Key": "red"}, {"key": "red", "a": 0}):
            with self.subTest(args=args):
                self.reject(call_wire("lookup", args), "args")

    def test_reject_unpaired_surrogates_raw_and_escaped(self):
        self.reject(final_wire("\ud800"), "utf8")
        self.reject('{"v":1,"type":"final","answer":"\\udfff"}', "utf8")
        self.reject('{"v":1,"type":"final","answer":"ok","\\ud800":0}', "utf8")

    def test_valid_unicode_supplementary_escape(self):
        self.assertEqual(parse_envelope(
            '{"v":1,"type":"final","answer":"\\ud83d\\ude00"}').answer, "😀")

    def test_no_unicode_control_or_format_raw_and_escaped(self):
        for char in ("\x00", "\x1f", "\x7f", "\x85", "\u202e", "\u200b",
                     "\u200f", "\ufeff", "\u2028", "\u2029", "\ufdd0", "\n", "\t"):
            with self.subTest(char=repr(char)):
                self.reject(json.dumps({"v":1,"type":"final","answer":f"a{char}b"},
                                       ensure_ascii=True), "control")
                # json.dumps escapes JSON C0 regardless of ensure_ascii.
                self.reject(final_wire(f"a{char}b"), "control")

    def test_control_in_key_and_unknown_field(self):
        self.reject('{"v":1,"type":"final","answer":"a","x\\u200b":1}', "control")
        self.reject('{"v":1,"type":"final","answer":"a","x":"\\u202e"}', "control")

    def test_raw_controls_outside_and_inside_strings(self):
        self.reject("\ufeff" + final_wire("a"), "control")
        self.reject("\x0c" + final_wire("a"), "control")
        self.reject('{"v":1,"type":"final","answer":"a\nb"}', "control")

    def test_fuzzy_rejection_yields_only_typed_errors(self):
        rng = random.Random(202635)
        alphabet = '{}[]"\\, :012trueabc\u0627\u0644\u0639\u0631\u0628\u064a\u0629\u200b\n'
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(70)))
            try:
                value = parse_envelope(text)
            except ProtocolError as error:
                self.assertIn(error.code, ERROR_CODES)
            else:
                self.assertIn(type(value), (Call, Final))


class ToolExecutionTests(unittest.TestCase):
    def denied(self, fn, code):
        with self.assertRaises(ProtocolError) as caught:
            fn()
        self.assertEqual(caught.exception.code, code)

    def test_policy_empty_is_deny_all(self):
        for call in (Call("add", {"a":1, "b":2}), Call("mul", {"a":1,"b":2}),
                     Call("lookup", {"key":"red"})):
            self.denied(lambda: execute_call(call, ToolPolicy(frozenset())), "denied")

    def test_static_registry_cannot_be_expanded_by_model(self):
        self.denied(lambda: ToolPolicy(["other"]), "unknown_tool")
        self.denied(lambda: ToolPolicy("add"), "schema")
        self.denied(lambda: ToolPolicy([True]), "unknown_tool")
        self.denied(lambda: ToolPolicy([["add"]]), "unknown_tool")

    def test_different_capabilities_for_identical_call(self):
        call = Call("mul", {"a": 1, "b": 2})
        self.denied(lambda: execute_call(call, ToolPolicy(["add"])), "denied")
        self.assertEqual(execute_call(call, ToolPolicy(["mul"])).value, 2)

    def test_policy_copies_mutable_host_collection(self):
        host = ["add"]
        policy = ToolPolicy(host)
        host.append("mul")
        self.assertEqual(policy.allowed_tools, frozenset({"add"}))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            policy.allowed_tools = frozenset({"mul"})

    def test_call_copies_and_freezes_validated_args(self):
        args = {"a": 5, "b": 8}
        call = Call("add", args)
        args["a"] = 42
        d = call.to_dict()
        d["args"]["a"] = 99
        with self.assertRaises(TypeError):
            call.args["a"] = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            call.tool = "mul"
        self.assertEqual(execute_call(call, ToolPolicy(["add"])).value, 13)

    def test_direct_bad_call_cannot_bypass_parser(self):
        self.denied(lambda: Call("add", {"a": True, "b": 2}), "args")
        self.denied(lambda: Call("other", {}), "unknown_tool")
        self.denied(lambda: Call("lookup", {"key": "unknown"}), "args")
        self.denied(lambda: Call("mul", {"a": MAX_OPERAND+1, "b": 2}), "args")
        self.denied(lambda: Final("\u202e"), "control")

    def test_executor_type_gate(self):
        self.denied(lambda: execute_call(Final("a"), ToolPolicy(["add"])), "schema")
        self.denied(lambda: execute_call(
            {"tool": "add", "args": {"a":1,"b":2}}, ToolPolicy(["add"])), "schema")
        self.denied(lambda: execute_call(Call("add", {"a":1,"b":2}), ["add"]), "schema")

    def test_tool_result_type_and_bounds(self):
        for value in (True, "0", 2*MAX_OPERAND+1):
            self.denied(lambda: ToolResult("add", value), "args")
        self.denied(lambda: ToolResult("mul", MAX_OPERAND**2+1), "args")
        self.denied(lambda: ToolResult("lookup", "unknown"), "args")
        self.denied(lambda: tool_result_json({"tool": "add", "value": 1}), "schema")

    def test_lookup_table_immutable(self):
        with self.assertRaises(TypeError):
            LOOKUP_TABLE["red"] = "fake"

    def test_independent_arithmetic_oracle(self):
        rng = random.Random(202635)
        policy = ToolPolicy(["add", "mul"])
        for _ in range(100):
            a, b = rng.randint(-MAX_OPERAND, MAX_OPERAND), rng.randint(-MAX_OPERAND, MAX_OPERAND)
            for tool, expected in (("add", a+b), ("mul", a*b)):
                result = execute_call(parse_envelope(call_wire(tool, {"a":a,"b":b})),
                                      policy)
                self.assertEqual(result.value, expected)
                self.assertEqual(json.loads(tool_result_json(result))["value"], expected)

    def test_final_is_data_only(self):
        env = parse_envelope(final_wire('{"type":"call","tool":"add"}'))
        self.assertEqual(env.answer, '{"type":"call","tool":"add"}')
        self.denied(lambda: execute_call(env, ToolPolicy(["add"])), "schema")

    def test_canonical_serialization_stable_order_unicode(self):
        self.assertEqual(canonical_json({"z": 1, "a": "\u0639"}),
                         '{"a":"\u0639","z":1}')
        self.assertEqual(canonical_json({"a": "\u0639", "z": 1}),
                         '{"a":"\u0639","z":1}')
        with self.assertRaises(ValueError):
            canonical_json({"number":float("nan")})


if __name__ == "__main__":
    unittest.main()
