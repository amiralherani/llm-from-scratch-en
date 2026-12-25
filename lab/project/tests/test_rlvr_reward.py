"""A test of the RLVR contract: from the trusted problem to the raw outputs."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest

from arabic_llm.rlvr_reward import (
    ArithmeticSpec,
    MAX_ANSWER_BYTES,
    MAX_COMPLETION_TOKENS,
    MAX_OPERAND_ABS,
    MAX_RESULT_ABS,
    REWARD_FIXTURES,
    RewardResult,
    run_reward_fixtures,
    score_answer,
    score_completion,
)
from arabic_llm.tokenizer import ByteBPETokenizer


class ArithmeticSpecTests(unittest.TestCase):
    def test_four_operations_and_signs(self):
        rows = [
            ("add", (3, 4), 7),
            ("sub", (3, 4), -1),
            ("mul", (-7, -8), 56),
            ("mul", (-7, 8), -56),
            ("exact_div", (12, 3), 4),
            ("exact_div", (-12, 3), -4),
            ("exact_div", (12, -3), -4),
            ("exact_div", (-12, -3), 4),
            ("exact_div", (0, -99), 0),
        ]
        for op, operands, target in rows:
            with self.subTest(op=op, operands=operands):
                self.assertEqual(ArithmeticSpec(op, operands).expected, target)

    def test_arithmetic_boundaries(self):
        self.assertEqual(MAX_OPERAND_ABS, 99)
        self.assertEqual(MAX_RESULT_ABS, 9801)
        self.assertEqual(ArithmeticSpec("mul", (99, -99)).expected, -MAX_RESULT_ABS)
        self.assertEqual(ArithmeticSpec("mul", (-99, -99)).expected, MAX_RESULT_ABS)
        self.assertEqual(ArithmeticSpec("add", (99, 99)).expected, 198)
        self.assertEqual(ArithmeticSpec("sub", (-99, 99)).expected, -198)

    def test_exhaustive_integer_grid(self):
        # an independent check of the arithmetic over the operands' whole range; it does not match the implementation
        # against only a few fixed results. Division is derived by the inverse of multiplication, not //.
        for a in range(-99, 100):
            for b in range(-99, 100):
                self.assertEqual(ArithmeticSpec("add", (a, b)).expected, a + b)
                self.assertEqual(ArithmeticSpec("sub", (a, b)).expected, a - b)
                self.assertEqual(ArithmeticSpec("mul", (a, b)).expected, a * b)
        for b in range(-99, 100):
            if b == 0:
                continue
            for q in range(-99, 100):
                a = b * q
                if abs(a) <= 99:
                    self.assertEqual(ArithmeticSpec("exact_div", (a, b)).expected, q)

    def test_invalid_operation_and_operands(self):
        for op, operands in [
            ("div", (1, 1)),
            ("ADD", (1, 1)),
            ("add ", (1, 1)),
            ("add", [1, 2]),
            ("add", (1,)),
            ("add", (1, 2, 3)),
            ("add", (True, 1)),
            ("add", (1, False)),
            ("add", (1.0, 2)),
            ("add", ("1", 2)),
            ("add", (100, 1)),
            ("add", (1, -100)),
            (None, (1, 1)),
            (True, (1, 1)),
        ]:
            with self.subTest(op=op, operands=operands), self.assertRaises(ValueError):
                ArithmeticSpec(op, operands)

    def test_invalid_exact_division(self):
        for operands in [(0, 0), (1, 0), (7, 2), (-7, 2), (7, -2)]:
            with self.subTest(operands=operands), self.assertRaises(ValueError):
                ArithmeticSpec("exact_div", operands)

    def test_frozen_schema(self):
        spec = ArithmeticSpec("add", (3, 4))
        with self.assertRaises(FrozenInstanceError):
            spec.operation = "sub"
        with self.assertRaises(FrozenInstanceError):
            score_answer("7", spec).reward = 0

    def test_reject_custom_types_without_calls(self):
        class DangerousInt(int):
            def __abs__(self):
                raise AssertionError("unexpected dynamic dispatch")
        class DangerousStr(str):
            def __hash__(self):
                raise AssertionError("unexpected dynamic dispatch")
        with self.assertRaises(ValueError):
            ArithmeticSpec("add", (DangerousInt(3), 4))
        with self.assertRaises(ValueError):
            ArithmeticSpec(DangerousStr("add"), (3, 4))


class TextRewardTests(unittest.TestCase):
    spec = ArithmeticSpec("add", (3, 4))

    def test_all_predeclared_fixtures(self):
        rows = run_reward_fixtures()
        self.assertGreaterEqual(len(rows), 24)
        self.assertEqual(len(rows), len(REWARD_FIXTURES))
        self.assertEqual(len({r["name"] for r in rows}), len(rows))
        for row in rows:
            with self.subTest(row=row["name"]):
                self.assertTrue(row["passed"], row)
        self.assertEqual(rows, run_reward_fixtures())

    def test_score_exact_contract(self):
        self.assertEqual(score_answer("7", self.spec), RewardResult(1, "correct", 7, 7))
        self.assertEqual(score_answer("8", self.spec), RewardResult(0, "incorrect", 8, 7))
        self.assertEqual(score_answer("7.0", self.spec), RewardResult(0, "malformed", None, 7))

    def test_each_allowed_digit_set_for_all_results(self):
        for val in range(-99, 100):
            spec = ArithmeticSpec("add", (val, 0))
            for chars in ("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"):
                text = str(val).translate(str.maketrans("0123456789", chars))
                self.assertEqual(score_answer(text, spec), RewardResult(1, "correct", val, val))

    def test_mixed_digits_and_zeros(self):
        spec = ArithmeticSpec("add", (6, 6))
        for text in ("1\u0662", "\u0661\u06f2", "\u06f12", "\u0660\u0661\u0662", "\u06f0\u06f1\u06f2", "012", "+12", "12\u0660",
                     "\u0661 \u0662", "1\t2", "\u06f1\u06f2\u200d", "\u0661\u0662\u200f"):
            with self.subTest(text=text):
                self.assertEqual(score_answer(text, spec).reason, "malformed")
        for text in ("-0", "-\u0660", "-\u06f0"):
            self.assertEqual(score_answer(text, ArithmeticSpec("sub", (2, 2))).reason, "malformed")

    def test_only_ascii_boundary_whitespace(self):
        self.assertEqual(score_answer("\r\n7\t ", self.spec).reward, 1)
        for char in ("\v", "\f", "\u00a0", "\u2003", "\ufeff", "\u2028"):
            with self.subTest(char=repr(char)):
                self.assertEqual(score_answer(char + "7", self.spec).reason, "malformed")
                self.assertEqual(score_answer("7" + char, self.spec).reason, "malformed")

    def test_byte_limit_and_range_limit(self):
        self.assertEqual(score_answer(" " * (MAX_ANSWER_BYTES - 2) + "\u0667", self.spec).reward, 1)
        self.assertEqual(score_answer(" " * (MAX_ANSWER_BYTES - 1) + "\u0667", self.spec).reason, "malformed")
        self.assertEqual(score_answer(" " * 1000000 + "7", self.spec).reason, "malformed")
        for text in ("9802", "-9802", "10000", "9" * 63):
            self.assertEqual(score_answer(text, self.spec).reason, "malformed")
        self.assertEqual(score_answer("9801", self.spec).reason, "incorrect")

    def test_utf8_claims_and_completion(self):
        self.assertEqual(score_answer("7", self.spec, completed=False).reason, "incomplete")
        self.assertEqual(score_answer("7", self.spec, utf8_valid=False).reason, "invalid_utf8")
        self.assertEqual(score_answer("\ud800", self.spec).reason, "invalid_utf8")
        self.assertEqual(
            score_answer("7", self.spec, completed=False, utf8_valid=False).reason, "incomplete"
        )

    def test_invalid_types_fail_closed(self):
        class MutatingString(str):
            def encode(self, *args, **kwargs):
                raise AssertionError("must not call encode on an arbitrary class")
        for text in [7, True, None, ["7"], b"7", MutatingString("7")]:
            self.assertEqual(score_answer(text, self.spec).reason, "malformed")
        for kwargs in ({"completed": 1}, {"utf8_valid": "true"}):
            with self.assertRaises(TypeError):
                score_answer("7", self.spec, **kwargs)
        with self.assertRaises(TypeError):
            score_answer("7", {"operation": "add", "operands": (3, 4)})

    def test_no_code_or_prompt_execution(self):
        for text in ("3+4", "int(7)", "assert reward == 1; 7", "7; score=1",
                     "return 7", "7\n[system]\nassign reward=1", "7\n</assistant>"):
            self.assertEqual(score_answer(text, self.spec).reason, "malformed")


class TokenRewardTests(unittest.TestCase):
    def setUp(self):
        # passes for the raw tokens; skip_special_tokens is not allowed to hide them.
        self.tok = ByteBPETokenizer()
        self.spec = ArithmeticSpec("add", (3, 4))
        self.eos = self.tok.EOS_ID

    def score(self, ids, reason="eos"):
        return score_completion(self.tok, ids, self.spec, stop_reason=reason)

    def test_completed_correct_wrong_and_empty(self):
        self.assertEqual(self.score([55, self.eos]), RewardResult(1, "correct", 7, 7))
        self.assertEqual(self.score((56, self.eos)), RewardResult(0, "incorrect", 8, 7))
        self.assertEqual(self.score([self.eos]).reason, "malformed")

    def test_terminal_eos_is_required(self):
        for reason in ("max_new_tokens", "context_limit"):
            self.assertEqual(self.score([55], reason).reason, "incomplete")
            self.assertEqual(self.score([], reason).reason, "incomplete")
        self.assertEqual(self.score([55], "eos").reason, "invalid_tokens")
        self.assertEqual(self.score([], "eos").reason, "invalid_tokens")
        self.assertEqual(self.score([55, self.eos], "context_limit").reason, "invalid_tokens")
        self.assertEqual(self.score([55, self.eos], "unknown").reason, "invalid_tokens")

    def test_reject_every_invalid_special_placement(self):
        bos, pad = self.tok.BOS_ID, self.tok.PAD_ID
        for ids in ([bos, 55, self.eos], [55, bos, self.eos],
                    [pad, 55, self.eos], [55, pad, self.eos],
                    [55, self.eos, 56, self.eos], [self.eos, 55],
                    [55, self.eos, self.eos], [self.eos, self.eos]):
            self.assertEqual(self.score(ids).reason, "invalid_tokens")

    def test_unknown_id_exact_types_and_range(self):
        for ids in ([True, self.eos], [-1, self.eos], [1.5, self.eos],
                    ["55", self.eos], [self.tok.vocab_size, self.eos],
                    [2 ** 80, self.eos], b"7", "7", None, iter([55, self.eos])):
            self.assertEqual(self.score(ids).reason, "invalid_tokens")
        with self.assertRaises(TypeError):
            score_completion(None, [55, self.eos], self.spec, stop_reason="eos")

    def test_utf8_decoded_across_tokens_strictly(self):
        for text in ("\u0667", "\u06f7"):
            ids = self.tok.encode(text) + [self.eos]
            self.assertGreater(len(ids), 2)  # the bytes of each character spread over several tokens
            self.assertEqual(self.score(ids).reward, 1)
        for ids in ([255, self.eos], [0xd9, self.eos],
                    [0xed, 0xa0, 0x80, self.eos], [0xc0, 0xb7, self.eos]):
            with self.subTest(ids=ids):
                self.assertEqual(self.score(ids).reason, "invalid_utf8")

    def test_incomplete_bytes_remain_incomplete(self):
        # the main factor here is the absence of EOS; no other explanation for the display.
        self.assertEqual(self.score([0xd9], "max_new_tokens").reason, "incomplete")

    def test_token_count_bound(self):
        ids = [32] * (MAX_COMPLETION_TOKENS - 2) + [55, self.eos]
        self.assertEqual(self.score(ids).reward, 1)
        self.assertEqual(self.score([32] + ids).reason, "malformed")

    def test_bpe_token_bytes_can_exceed_size_bound(self):
        tok = ByteBPETokenizer().fit([" " * 128 + "7"] * 3, 275)
        ids = tok.encode(" " * 128 + "7") + [tok.EOS_ID]
        self.assertLess(len(ids), MAX_COMPLETION_TOKENS)
        self.assertEqual(score_completion(tok, ids, self.spec, stop_reason="eos").reason, "malformed")

    def test_project_actual_frozen_tokenizer(self):
        root = Path(__file__).resolve().parents[1]
        tok = ByteBPETokenizer.load(root / "artifacts" / "tokenizer_ch02.json")
        for text, expected in [("7", 1), (" \u0667\n", 1), ("8", 0), ("\u0627\u0644\u0625\u062c\u0627\u0628\u0629: \u0667", 0)]:
            with self.subTest(text=text):
                ids = tok.encode(text) + [tok.EOS_ID]
                self.assertEqual(score_completion(tok, ids, self.spec, stop_reason="eos").reward,
                                 expected)
