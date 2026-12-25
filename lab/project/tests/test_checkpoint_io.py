"""CH21: snapshot archive fidelity, integrity, malformed inputs, atomicity."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import torch

from arabic_llm import checkpoint_io as io


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


class CheckpointIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "snapshot.zip"
        self.metadata = {"kind": "test", "counter": 2, "\u0639\u0631\u0628\u064a": [True, None, 0.5]}
        self.tensors = {
            "model.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).T,
            "optimizer.m": torch.tensor([0.25, -0.0], dtype=torch.float64),
            "rng.cpu": torch.tensor([0, 1, 2, 255], dtype=torch.uint8),
            "int": torch.tensor([-2**63, 2**63-1], dtype=torch.int64),
            "scalar": torch.tensor(5.5, dtype=torch.float64),
            "empty": torch.empty((0, 3), dtype=torch.float32),
        }
        io.write_checkpoint(self.path, self.metadata, self.tensors)

    def rewrite(self, modify, *, compression=zipfile.ZIP_STORED, extras=()):
        with zipfile.ZipFile(self.path) as z:
            members = {n: z.read(n) for n in z.namelist()}
        modify(members)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.path, "w", compression=compression) as z:
                for k, v in (*members.items(), *extras):
                    z.writestr(k, v)

    def manifest_change(self, modify):
        def f(members):
            m = json.loads(members[io.MANIFEST])
            modify(m)
            members[io.MANIFEST] = canonical(m)
        self.rewrite(f)

    def assert_rejected(self):
        with self.assertRaises(ValueError):
            io.read_checkpoint(self.path)

    def test_all_dtype_shape_values_and_contiguous(self):
        meta, tensors = io.read_checkpoint(self.path)
        self.assertEqual(meta, self.metadata)
        self.assertEqual(set(tensors), set(self.tensors))
        for name, expected in self.tensors.items():
            actual = tensors[name]
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.device.type, "cpu")
            self.assertTrue(actual.is_contiguous())
            self.assertFalse(actual.requires_grad)
            self.assertTrue(torch.equal(actual, expected))

    def test_exact_fp64_negative_zero_payload(self):
        _, tensors = io.read_checkpoint(self.path)
        self.assertTrue(torch.signbit(tensors["optimizer.m"][1]).item())

    def test_deterministic_byte_archive_order(self):
        p = self.root / "second.zip"
        io.write_checkpoint(p, dict(reversed(list(self.metadata.items()))),
                            dict(reversed(list(self.tensors.items()))))
        self.assertEqual(p.read_bytes(), self.path.read_bytes())

    def test_empty_mapping_roundtrip(self):
        io.write_checkpoint(self.path, {}, {})
        self.assertEqual(io.read_checkpoint(self.path), ({}, {}))

    def test_read_independent_storage(self):
        _, a = io.read_checkpoint(self.path)
        a["model.weight"].fill_(-1)
        _, b = io.read_checkpoint(self.path)
        self.assertTrue(torch.equal(b["model.weight"], self.tensors["model.weight"]))

    def test_raw_little_endian_and_manifest(self):
        with zipfile.ZipFile(self.path) as z:
            m = json.loads(z.read(io.MANIFEST))
            spec = next(x for x in m["tensors"] if x["name"] == "scalar")
            raw = z.read(spec["member"])
            self.assertEqual(raw, struct.pack("<d", 5.5))
            self.assertEqual(spec["sha256"], sha256(raw).hexdigest())
            self.assertEqual(m["byte_order"], "little")

    def test_successful_replace(self):
        io.write_checkpoint(self.path, {"counter": 3}, {"weight": torch.ones(1)})
        meta, ts = io.read_checkpoint(self.path)
        self.assertEqual(meta, {"counter": 3})
        self.assertEqual(set(ts), {"weight"})

    def test_nonfinite_tensor_does_not_replace_or_leak_temp(self):
        old = self.path.read_bytes()
        with self.assertRaises(ValueError):
            io.write_checkpoint(self.path, {}, {"bad": torch.tensor([float("nan")])})
        self.assertEqual(old, self.path.read_bytes())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_failed_replace_preserves_previous(self):
        old = self.path.read_bytes()
        with patch.object(io.os, "replace", side_effect=OSError("simulated")):
            with self.assertRaises(OSError):
                io.write_checkpoint(self.path, {}, {"weight": torch.ones(1)})
        self.assertEqual(old, self.path.read_bytes())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_invalid_json_metadata_values(self):
        for value in (float("nan"), float("inf"), (1, 2), {1: "key"},
                      torch.tensor(1), 2**129, "\ud800"):
            with self.subTest(value=repr(value)):
                with self.assertRaises((ValueError, UnicodeError)):
                    io.write_checkpoint(self.path, {"bad": value}, {})

    def test_unsupported_tensors(self):
        for value in (torch.ones(1, dtype=torch.float16), torch.ones(1, dtype=torch.bfloat16),
                      torch.ones(1, dtype=torch.int32), torch.ones(1, dtype=torch.bool),
                      torch.ones((2,2)).to_sparse(), torch.empty(1, device="meta")):
            with self.subTest(dtype=value.dtype, layout=value.layout, device=value.device):
                with self.assertRaises(ValueError):
                    io.write_checkpoint(self.path, {}, {"bad": value})

    def test_invalid_tensor_name(self):
        for name in ("", "line\nbreak", "x"*513, 1):
            with self.subTest(name=repr(name)):
                with self.assertRaises(ValueError):
                    io.write_checkpoint(self.path, {}, {name: torch.zeros(1)})

    def test_write_tensor_bound(self):
        with patch.object(io, "MAX_TENSOR_BYTES", 40):
            with self.assertRaises(ValueError):
                io.write_checkpoint(self.path, {}, {"x": torch.ones(11)})

    def test_write_total_bound(self):
        with patch.object(io, "MAX_TOTAL_TENSOR_BYTES", 10):
            with self.assertRaises(ValueError):
                io.write_checkpoint(self.path, {}, {"a": torch.ones(2), "b": torch.ones(2)})

    def test_metadata_byte_bound(self):
        with patch.object(io, "MAX_METADATA_BYTES", 8):
            with self.assertRaises(ValueError):
                io.write_checkpoint(self.path, {"x": "long text"}, {})

    def test_write_read_symlink_refused(self):
        link = self.root / "link"
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            io.read_checkpoint(link)
        with self.assertRaises(ValueError):
            io.write_checkpoint(link, {}, {})

    def test_wrong_version_and_type(self):
        for value in (2, True):
            with self.subTest(value=value):
                io.write_checkpoint(self.path, self.metadata, self.tensors)
                self.manifest_change(lambda m: m.update(version=value))
                self.assert_rejected()

    def test_invalid_format(self):
        self.manifest_change(lambda m: m.update(format="external"))
        self.assert_rejected()

    def test_duplicate_json_keys(self):
        self.rewrite(lambda m: m.update({io.MANIFEST: b'{"a":1,"a":2}'}))
        self.assert_rejected()

    def test_noncanonical_json(self):
        self.rewrite(lambda m: m.update({io.MANIFEST: b' ' + m[io.MANIFEST]}))
        self.assert_rejected()

    def test_metadata_hash_mismatch(self):
        self.rewrite(lambda m: m.update({io.METADATA: m[io.METADATA].replace(b"test", b"xxxx")}))
        self.assert_rejected()

    def test_tensor_hash_mismatch_even_zip_crc_valid(self):
        def modify(members):
            name = "tensor-000001.bin"
            raw = members[name]
            self.assertTrue(raw)
            members[name] = bytes([raw[0] ^ 1])+raw[1:]
        self.rewrite(modify)
        self.assert_rejected()

    def test_invalid_shape_and_length_and_dtype(self):
        for key, value in (("shape", [True]), ("shape", [2**31]), ("shape", [-1]),
                           ("dtype", "float16"), ("nbytes", True), ("nbytes", 100),
                           ("member", "../file"), ("sha256", "X"*64)):
            with self.subTest(key=key, value=value):
                io.write_checkpoint(self.path, self.metadata, self.tensors)
                self.manifest_change(lambda m: m["tensors"][0].update({key: value}))
                self.assert_rejected()

    def test_duplicate_tensor_name(self):
        self.manifest_change(lambda m: m["tensors"][1].update(name=m["tensors"][0]["name"]))
        self.assert_rejected()

    def test_missing_member(self):
        self.rewrite(lambda m: m.pop("tensor-000000.bin"))
        self.assert_rejected()

    def test_extra_member(self):
        self.rewrite(lambda m: m.update({"tensor-999999.bin":b""}))
        self.assert_rejected()

    def test_path_traversal_member(self):
        self.rewrite(lambda m: m.update({"../secret":b""}))
        self.assert_rejected()
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_duplicate_zip_member(self):
        self.rewrite(lambda m: None, extras=((io.METADATA, b"{}"),))
        self.assert_rejected()

    def test_compressed_zip_refused(self):
        self.rewrite(lambda m: None, compression=zipfile.ZIP_DEFLATED)
        self.assert_rejected()

    def test_symlink_zip_member_refused(self):
        with zipfile.ZipFile(self.path) as z:
            members = {n: z.read(n) for n in z.namelist()}
        with zipfile.ZipFile(self.path, "w") as z:
            for name, raw in members.items():
                info = zipfile.ZipInfo(name)
                if name == io.METADATA:
                    info.create_system = 3
                    info.external_attr = 0o120777<<16
                z.writestr(info, raw)
        self.assert_rejected()

    def test_truncated_zip(self):
        self.path.write_bytes(self.path.read_bytes()[:-23])
        self.assert_rejected()

    def test_trailing_bytes_refused(self):
        self.path.write_bytes(self.path.read_bytes()+b"extra")
        self.assert_rejected()

    def test_invalid_zip_crc(self):
        raw = bytearray(self.path.read_bytes())
        position = raw.find(canonical(self.metadata))
        self.assertGreaterEqual(position,0)
        raw[position] ^= 1
        self.path.write_bytes(raw)
        self.assert_rejected()

    def test_rehashed_nonfinite_float_still_refused(self):
        def modify(members):
            manifest = json.loads(members[io.MANIFEST])
            spec = next(x for x in manifest["tensors"] if x["name"] == "scalar")
            raw = struct.pack("<d", float("inf"))
            spec["sha256"] = sha256(raw).hexdigest()
            members[spec["member"]] = raw
            members[io.MANIFEST] = canonical(manifest)
        self.rewrite(modify)
        self.assert_rejected()

    def test_rehashed_metadata_duplicate_keys_refused(self):
        def modify(members):
            raw = b'{"x":1,"x":2}'
            manifest = json.loads(members[io.MANIFEST])
            manifest["metadata"] = {"sha256": sha256(raw).hexdigest(), "nbytes":len(raw)}
            members[io.MANIFEST] = canonical(manifest)
            members[io.METADATA] = raw
        self.rewrite(modify)
        self.assert_rejected()


if __name__ == "__main__":
    unittest.main()
