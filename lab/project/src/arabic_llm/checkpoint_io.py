"""CH21: a deterministic checkpoint container from JSON and tensor bytes, without pickle.

The functions check the structure, the limits and the fingerprints; SHA-256 is not a signature and does not prove
who wrote it. Saving writes a temporary file next to the final one, then fsync and replace.
We promise no survival on power loss or a race with another writer, and we do not load files from
untrusted paths into a model before their state is checked in the layer above.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
from tempfile import mkstemp
import zipfile

import torch

FORMAT = "arabic_llm.training_checkpoint"
VERSION = 1
MANIFEST = "manifest.json"
METADATA = "metadata.json"
MAX_TENSORS = 4096
MAX_TENSOR_BYTES = 256 * 1024**2
MAX_TOTAL_TENSOR_BYTES = 512 * 1024**2
MAX_METADATA_BYTES = 2 * 1024**2
MAX_MANIFEST_BYTES = 4 * 1024**2
MAX_CENTRAL_DIRECTORY_BYTES = 1024**2
MAX_ARCHIVE_BYTES = MAX_TOTAL_TENSOR_BYTES + MAX_METADATA_BYTES + MAX_MANIFEST_BYTES + 2 * MAX_CENTRAL_DIRECTORY_BYTES
MAX_RANK = 16
MAX_DIM = 2**31 - 1
MAX_NAME_BYTES = 512
CHUNK_BYTES = 256 * 1024
_DTYPES = {"float32": (torch.float32, 4), "float64": (torch.float64, 8),
           "uint8": (torch.uint8, 1), "int64": (torch.int64, 8)}
_DTYPE_NAMES = {dtype: name for name, (dtype, _) in _DTYPES.items()}
_EOCD = struct.Struct("<4s4H2LH")


def _endian() -> None:
    if sys.byteorder != "little":
        raise RuntimeError("CH21 checkpoint requires a little-endian host")


def _json_value(value, depth=0) -> None:
    if depth > 64:
        raise ValueError("metadata exceeds JSON nesting bound")
    if value is None or type(value) is bool:
        return
    if type(value) is int:
        if value.bit_length() > 128:
            raise ValueError("JSON integer exceeds 128-bit bound")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON float must be finite")
        return
    if type(value) is str:
        value.encode("utf-8", errors="strict")
        return
    if type(value) is list:
        for item in value:
            _json_value(item, depth+1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("JSON object keys must be strings")
            key.encode("utf-8", errors="strict")
            _json_value(item, depth+1)
        return
    raise ValueError("metadata accepts only JSON-native types")


def _canonical_json(value) -> bytes:
    _json_value(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _decode_json(raw: bytes) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_invalid_constant)
        if type(value) is not dict or _canonical_json(value) != raw:
            raise ValueError("expected canonical JSON object")
        return value
    except (UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("invalid checkpoint JSON") from exc


def _name(name):
    if (type(name) is not str or not name or not name.isprintable()
            or len(name.encode("utf-8")) > MAX_NAME_BYTES):
        raise ValueError("invalid checkpoint tensor name")
    return name


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected lowercase SHA-256")
    return value


def _shape_nbytes(shape, dtype_name):
    if type(shape) is not list or len(shape) > MAX_RANK:
        raise ValueError("invalid checkpoint tensor shape")
    if any(type(d) is not int or not 0 <= d <= MAX_DIM for d in shape):
        raise ValueError("invalid checkpoint tensor dimension")
    if type(dtype_name) is not str or dtype_name not in _DTYPES:
        raise ValueError("unsupported checkpoint tensor dtype")
    # we also limit the product of the non-zero dimensions, to prevent an overflow on reshape.
    itemsize = _DTYPES[dtype_name][1]
    if math.prod(max(1, d) for d in shape) * itemsize > MAX_TENSOR_BYTES:
        raise ValueError("checkpoint tensor exceeds shape or byte bound")
    return math.prod(shape) * itemsize


def _tensor_spec(name, tensor, index):
    _name(name)
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        raise TypeError("checkpoint tensor must be dense Tensor or Parameter")
    if (tensor.layout != torch.strided or tensor.device.type not in ("cpu", "cuda")
            or tensor.dtype not in _DTYPE_NAMES or tensor.is_nested
            or tensor.is_conj() or tensor.is_neg()):
        raise ValueError("unsupported checkpoint tensor layout, dtype or device")
    dtype = _DTYPE_NAMES[tensor.dtype]
    shape = list(tensor.shape)
    nbytes = _shape_nbytes(shape, dtype)
    return dict(name=name, member=f"tensor-{index:06d}.bin",
                shape=shape, dtype=dtype, nbytes=nbytes)


def _zip_info(name):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    return info


def _write_tensor(archive, spec, tensor):
    # an independent CPU copy; we do not affect grad or the shape of the source tensor.
    value = tensor.detach().to(device="cpu", copy=True).contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError("checkpoint tensor contains nonfinite values")
    b = value.reshape(-1).view(torch.uint8)
    if b.numel() != spec["nbytes"]:
        raise ValueError("tensor changed during checkpoint write")
    digest = sha256()
    with archive.open(_zip_info(spec["member"]), "w") as stream:
        for chunk in b.split(CHUNK_BYTES):
            raw = bytes(chunk.tolist())
            digest.update(raw)
            stream.write(raw)
    return {**spec, "sha256": digest.hexdigest()}


def write_checkpoint(path: str | Path, metadata: dict,
                     tensors: dict[str, torch.Tensor]) -> None:
    """Create or replace one container; the target does not change if the setup fails.

    It assumes the training state does not change during the snapshot, and that the target folder exists.
    There is no concurrent-write lock; the last successful replace is the one that stays.
    """
    _endian()
    if type(metadata) is not dict or type(tensors) is not dict:
        raise TypeError("expected metadata and tensors dictionaries")
    if len(tensors) > MAX_TENSORS:
        raise ValueError("too many checkpoint tensors")
    if len(metadata_raw := _canonical_json(metadata)) > MAX_METADATA_BYTES:
        raise ValueError("checkpoint metadata exceeds byte bound")
    if any(type(name) is not str for name in tensors):
        raise ValueError("checkpoint tensor keys must be strings")
    specs = [_tensor_spec(name, tensors[name], i)
             for i, name in enumerate(sorted(tensors))]
    if sum(spec["nbytes"] for spec in specs) > MAX_TOTAL_TENSOR_BYTES:
        raise ValueError("checkpoint total tensor bytes exceed bound")
    path = Path(path)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("checkpoint destination must be a regular nonsymlink file")
    fd, temporary = mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w+b") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED,
                                 allowZip64=False) as archive:
                archive.writestr(_zip_info(METADATA), metadata_raw)
                entries = [_write_tensor(archive, spec, tensors[spec["name"]])
                           for spec in specs]
                manifest_raw = _canonical_json(dict(
                    format=FORMAT, version=VERSION, byte_order="little",
                    metadata=dict(nbytes=len(metadata_raw), sha256=sha256(metadata_raw).hexdigest()),
                    tensors=entries))
                if len(manifest_raw) > MAX_MANIFEST_BYTES:
                    raise ValueError("checkpoint manifest exceeds byte bound")
                archive.writestr(_zip_info(MANIFEST), manifest_raw)
            output.flush()
            if output.tell() > MAX_ARCHIVE_BYTES:
                raise ValueError("checkpoint archive exceeds byte bound")
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _preflight_archive(stream):
    # we do not allow ZIP64, a comment or an appended part; and we limit the center before ZipFile.
    size = os.fstat(stream.fileno()).st_size
    if not _EOCD.size <= size <= MAX_ARCHIVE_BYTES:
        raise ValueError("checkpoint archive exceeds byte bound or is truncated")
    stream.seek(size - _EOCD.size)
    signature, disk, cd_disk, disk_entries, entries, cd_size, cd_offset, comment = _EOCD.unpack(stream.read(_EOCD.size))
    if (signature != b"PK\x05\x06" or disk or cd_disk or comment
            or entries != disk_entries or not 2 <= entries <= MAX_TENSORS+2
            or not 0 < cd_size <= MAX_CENTRAL_DIRECTORY_BYTES
            or not 0 < cd_offset < size or cd_offset + cd_size != size - _EOCD.size):
        raise ValueError("unsupported or malformed checkpoint ZIP ending")
    stream.seek(0)
    if stream.read(4) != b"PK\x03\x04":
        raise ValueError("invalid checkpoint ZIP starting signature")
    stream.seek(0)


def _archive_members(archive):
    result = {}
    infos = archive.infolist()
    if not 2 <= len(infos) <= MAX_TENSORS + 2:
        raise ValueError("invalid checkpoint ZIP member count")
    for info in infos:
        if (info.filename in result or info.filename != info.orig_filename
                or info.is_dir() or info.compress_type != zipfile.ZIP_STORED
                or info.flag_bits or info.file_size != info.compress_size
                or info.extra or info.comment or info.header_offset < 0
                or (info.filename not in (MANIFEST, METADATA)
                    and re.fullmatch(r"tensor-[0-9]{6}\.bin", info.filename) is None)):
            raise ValueError("checkpoint has duplicate or unsupported ZIP members")
        mode = info.external_attr >> 16
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG):
            raise ValueError("checkpoint ZIP member must be a regular file")
        if not 0 <= info.file_size <= MAX_TENSOR_BYTES:
            raise ValueError("checkpoint member exceeds size bound")
        result[info.filename] = info
    if MANIFEST not in result or METADATA not in result:
        raise ValueError("checkpoint missing metadata or manifest")
    return result


def _check_manifest(manifest, members):
    if (set(manifest) != {"format", "version", "byte_order", "metadata", "tensors"}
            or manifest["format"] != FORMAT or type(manifest["version"]) is not int
            or manifest["version"] != VERSION or manifest["byte_order"] != "little"):
        raise ValueError("unsupported checkpoint manifest format/version")
    meta = manifest["metadata"]
    if (type(meta) is not dict or set(meta) != {"nbytes", "sha256"}
            or type(meta["nbytes"]) is not int or not 0 <= meta["nbytes"] <= MAX_METADATA_BYTES
            or members[METADATA].file_size != meta["nbytes"]):
        raise ValueError("checkpoint metadata size or manifest mismatch")
    _digest(meta["sha256"])
    entries = manifest["tensors"]
    if type(entries) is not list or len(entries) > MAX_TENSORS:
        raise ValueError("invalid checkpoint tensor manifest")
    total, previous = 0, None
    expected = {MANIFEST, METADATA}
    for i, spec in enumerate(entries):
        if type(spec) is not dict or set(spec) != {"name", "member", "shape", "dtype", "nbytes", "sha256"}:
            raise ValueError("invalid checkpoint tensor entry")
        name = _name(spec["name"])
        member = f"tensor-{i:06d}.bin"
        if previous is not None and name <= previous:
            raise ValueError("checkpoint tensor names must be unique and sorted")
        previous = name
        nbytes = _shape_nbytes(spec["shape"], spec["dtype"])
        if (spec["member"] != member or type(spec["nbytes"]) is not int
                or spec["nbytes"] != nbytes or member not in members
                or members[member].file_size != nbytes):
            raise ValueError("checkpoint tensor shape, member or byte count mismatch")
        _digest(spec["sha256"])
        expected.add(member)
        total += nbytes
        if total > MAX_TOTAL_TENSOR_BYTES:
            raise ValueError("checkpoint total tensor bytes exceed bound")
    if expected != set(members):
        raise ValueError("checkpoint contains unexpected ZIP members")


def _read_tensor(archive, info, spec):
    raw = bytearray()
    digest = sha256()
    with archive.open(info, "r") as stream:
        remaining = spec["nbytes"]
        while remaining:
            part = stream.read(min(CHUNK_BYTES, remaining))
            if not part:
                raise ValueError("truncated checkpoint tensor")
            remaining -= len(part)
            raw.extend(part)
            digest.update(part)
        if stream.read(1):
            raise ValueError("oversized checkpoint tensor")
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError("checkpoint tensor SHA-256 mismatch")
    dtype = _DTYPES[spec["dtype"]][0]
    if raw:
        value = torch.frombuffer(raw, dtype=dtype).reshape(spec["shape"]).clone()
    else:
        value = torch.empty(spec["shape"], dtype=dtype)
    if value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError("checkpoint tensor contains nonfinite values")
    return value


def read_checkpoint(path: str | Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Read one container into independent CPU tensors, without extracting/running any member."""
    _endian()
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("checkpoint source must be a regular nonsymlink file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("checkpoint source must be regular file")
            _preflight_archive(stream)
            with zipfile.ZipFile(stream, "r") as archive:
                members = _archive_members(archive)
                if members[MANIFEST].file_size > MAX_MANIFEST_BYTES:
                    raise ValueError("checkpoint manifest exceeds byte bound")
                manifest = _decode_json(archive.read(members[MANIFEST]))
                _check_manifest(manifest, members)
                metadata_raw = archive.read(members[METADATA])
                if sha256(metadata_raw).hexdigest() != manifest["metadata"]["sha256"]:
                    raise ValueError("checkpoint metadata SHA-256 mismatch")
                metadata = _decode_json(metadata_raw)
                tensors = {spec["name"]: _read_tensor(archive, members[spec["member"]], spec)
                           for spec in manifest["tensors"]}
                return metadata, tensors
    except (zipfile.BadZipFile, EOFError, struct.error, UnicodeError) as exc:
        raise ValueError("malformed or corrupt checkpoint archive") from exc
