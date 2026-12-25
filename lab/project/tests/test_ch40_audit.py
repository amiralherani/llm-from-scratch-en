from hashlib import sha256
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

p = Path(__file__).resolve().parents[1] / "scripts/audit_ch40.py"
spec = importlib.util.spec_from_file_location("audit_ch40", p)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def h(raw):
    return sha256(raw).hexdigest()


class CH40AuditTests(unittest.TestCase):
    def test_parent_inventory_is_pinned(self):
        r = a.verify_parent(a.ROOT)
        self.assertEqual(r["immutable_verified_files"], 1020)
        self.assertEqual(r["parent_inventory_files"], 1022)
        self.assertEqual(set(r["mutable_documentation_paths"]), {"CHANGELOG.md", "README.md"})

    def test_all_checkpoint_model_bytes_and_shapes(self):
        c = a.read_json(a.ROOT / a.MODEL_CONFIG)
        for stage in a.STAGES:
            with self.subTest(stage=stage):
                row = a.inspect_checkpoint(a.ROOT, stage, c)
                self.assertEqual(row["model_tensor_count"], 38)
                self.assertEqual(row["parameters"], 918656)

    def test_no_stage_promoted(self):
        q = a.verify_evaluations(a.ROOT, {s: {**v, "parameters": 918656} for s, v in a.STAGES.items()})
        self.assertIsNone(q["promoted_stage"])
        self.assertEqual(q["quality_gate"], "not_demonstrated")
        for row in q["by_stage"].values():
            self.assertEqual((row["exact_correct"], row["exact_attempts"]), (0, 24))
            self.assertEqual((row["valid_tool_schema"], row["tool_attempts"]), (0, 6))

    def test_inventory_rejects_duplicate_self_and_malformed(self):
        d = "0" * 64
        for raw in [f"{d}  a\n{d}  a\n", f"{d}  SHA256SUMS.txt\n", "x  b\n", ""]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                a.parse_inventory(raw.encode())

    def test_inventory_path_traversal_and_windows_paths(self):
        for name in ["../b", "/a", "a/../b", "a//b", "a/./b", "C:/a", "a\\b", "./b"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.safe_path(name)

    def test_inventory_detects_hash_and_missing_file(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "f.txt"
            path.write_bytes(b"safe")
            inventory = {"f.txt": h(b"safe")}
            self.assertEqual(a.check_inventory(root, inventory), 1)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                a.check_inventory(root, inventory)
            path.unlink()
            with self.assertRaises(ValueError):
                a.check_inventory(root, inventory)

    def test_mutable_paths_still_must_exist(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "README.md"
            p.write_bytes(b"new")
            inventory = {"README.md": h(b"old")}
            self.assertEqual(a.check_inventory(root, inventory, a.PARENT_MUTABLE), 0)
            p.unlink()
            with self.assertRaises(ValueError):
                a.check_inventory(root, inventory, a.PARENT_MUTABLE)

    def test_final_exact_file_set(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            entries = {}
            for rel in (a.RELEASE_MANIFEST, a.PARENT_MANIFEST):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(rel.encode())
                entries[rel] = h(rel.encode())
            (root / "SHA256SUMS.txt").write_text(
                "".join(f"{d}  {rel}\n" for rel, d in entries.items()), encoding="utf-8")
            self.assertEqual(a.verify_final_inventory(root), 2)
            (root / "unlisted.txt").write_bytes(b"new")
            with self.assertRaises(ValueError):
                a.verify_final_inventory(root)

    def test_inventory_rejects_symbolic_link(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "target").write_bytes(b"a")
            try:
                (root / "alias").symlink_to(root / "target")
            except OSError:
                self.skipTest("symlinks unavailable")
            with self.assertRaises(ValueError):
                a.check_inventory(root, {"alias": h(b"a")})

    def test_duplicate_json_keys_or_nan_rejected(self):
        for raw in [b'{"a": 1, "a": 2}', b'{"x": NaN}', b'{"x": Infinity}']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                a.parse_json(raw)


if __name__ == "__main__":
    unittest.main()
