"""A test of the sample selection rule on synthetic data only."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_ch29_generation import select_first_group


class TestCH29DirectOracleSelection(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": f"id-{group}-{language}", "group_id": group, "language": language}
            for group in ("d", "c", "b", "a") for language in ("en", "ar")
        ]

    def test_fixed_selection_permutation(self):
        expected = ["id-a-ar", "id-a-en"]
        self.assertEqual([r["id"] for r in select_first_group(self.rows)], expected)
        self.assertEqual([r["id"] for r in select_first_group(list(reversed(self.rows)))], expected)

    def test_reject_missing_duplicate(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            select_first_group(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "coverage"):
            select_first_group(self.rows[:-1] + [self.rows[0]])

    def test_reject_incomplete_language_pair(self):
        bad = [dict(r) for r in self.rows]
        bad[-1]["language"] = "en"
        with self.assertRaisesRegex(ValueError, "languages"):
            select_first_group(bad)


if __name__ == "__main__":
    unittest.main()
