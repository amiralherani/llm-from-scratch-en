"""CH18: chunking next-token pairs, and packing independent segments into one row."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import random

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .corpus import SPLIT_NAMES, validate_splits
from .data_contract import FrozenData
from .tensor_batch import IGNORE_INDEX
from .tokenizer import ByteBPETokenizer

PAD = ByteBPETokenizer.PAD_ID
BOS = ByteBPETokenizer.BOS_ID
EOS = ByteBPETokenizer.EOS_ID
PAD_SEGMENT = PAD_POSITION = -1


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _check_vocab(vocab_size: int) -> None:
    if type(vocab_size) is not int or not (
        ByteBPETokenizer.BASE_VOCAB_SIZE <= vocab_size <= torch.iinfo(torch.long).max
    ):
        raise ValueError("invalid vocabulary size")


def _check_split(split: str | None) -> None:
    if split is not None and (type(split) is not str or split not in SPLIT_NAMES):
        raise ValueError("split must be train, val, test or None for synthetic input")


@dataclass(frozen=True)
class Segment:
    """A segment of one document's pairs, offset in its original target sequence.

    doc_target_count includes the real EOS target. No new EOS or BOS is added when chunking.
    """

    doc_id: str
    offset: int
    doc_target_count: int
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    split: str | None = None

    def __post_init__(self) -> None:
        if type(self.doc_id) is not str or not self.doc_id.strip():
            raise ValueError("doc_id must be a nonblank string")
        _nonnegative_int(self.offset, "offset")
        _positive_int(self.doc_target_count, "doc_target_count")
        _check_split(self.split)
        if type(self.input_ids) is not tuple or type(self.labels) is not tuple:
            raise TypeError("segment IDs must be immutable tuples")
        if not self.input_ids or len(self.input_ids) != len(self.labels):
            raise ValueError("segment inputs and labels must have equal positive length")
        if self.offset + self.length > self.doc_target_count:
            raise ValueError("segment exceeds document target count")
        if any(type(i) is not int or i < 0 for i in self.input_ids + self.labels):
            raise ValueError("segment IDs must be nonnegative integers")
        if self.input_ids[1:] != self.labels[:-1]:
            raise ValueError("segment labels must be shifted by one token")
        if self.offset == 0:
            if self.input_ids[0] != BOS:
                raise ValueError("initial segment must start with BOS")
        elif self.input_ids[0] in ByteBPETokenizer.SPECIAL_IDS:
            raise ValueError("continuation must start with an original content token")
        if any(i in ByteBPETokenizer.SPECIAL_IDS for i in self.input_ids[1:]):
            raise ValueError("special token inside segment input content")
        expected_eos = [self.length - 1] if self.is_final else []
        if [i for i, token in enumerate(self.labels) if token == EOS] != expected_eos:
            raise ValueError("EOS must occur only at the last target of the document")
        if any(i in (BOS, PAD) for i in self.labels):
            raise ValueError("BOS and PAD must not be supervised targets")

    @property
    def length(self) -> int:
        return len(self.labels)

    @property
    def target_count(self) -> int:
        return self.length

    @property
    def is_final(self) -> bool:
        return self.offset + self.length == self.doc_target_count


@dataclass(frozen=True)
class PackedRow:
    """An unpadded row holding whole segments, with no prediction pair between two segments."""

    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        if type(self.segments) is not tuple or not self.segments:
            raise ValueError("row must contain a nonempty tuple of segments")
        if not all(isinstance(s, Segment) for s in self.segments):
            raise TypeError("row can contain only Segment instances")
        if len({s.split for s in self.segments}) != 1:
            raise ValueError("cannot pack segments from different splits")
        if len({(s.doc_id, s.offset) for s in self.segments}) != len(self.segments):
            raise ValueError("duplicate segment in row")

    @property
    def length(self) -> int:
        return sum(s.length for s in self.segments)

    @property
    def target_count(self) -> int:
        return self.length

    @property
    def split(self) -> str | None:
        return self.segments[0].split


def chunk_content_ids(
    doc_id: str, content_ids: Iterable[int], *, vocab_size: int,
    chunk_length: int, split: str | None = None,
) -> tuple[Segment, ...]:
    """Shift the document first, then chunk (x,y) pairs; each target once, up to EOS."""
    _check_vocab(vocab_size)
    _positive_int(chunk_length, "chunk_length")
    if isinstance(content_ids, (str, bytes, bytearray)):
        raise TypeError("content IDs must be integer tokens")
    ids = tuple(content_ids)
    if any(type(i) is not int or not 0 <= i < vocab_size or
           i in ByteBPETokenizer.SPECIAL_IDS for i in ids):
        raise ValueError("content contains unknown, reserved or noninteger token")
    inputs, labels = (BOS, *ids), (*ids, EOS)
    n = len(labels)
    return tuple(Segment(doc_id, start, n, inputs[start:start + chunk_length],
                         labels[start:start + chunk_length], split)
                 for start in range(0, n, chunk_length))


def pack_segments(segments: Iterable[Segment], *, context_length: int,
                  pack: bool = True) -> tuple[PackedRow, ...]:
    """Next-fit greedy; no reordering and no splitting of a segment after its limits are set."""
    _positive_int(context_length, "context_length")
    if type(pack) is not bool:
        raise ValueError("pack must be boolean")
    rows: list[PackedRow] = []
    current: list[Segment] = []
    length = 0
    observed_split: str | None = None
    for segment in segments:
        if not isinstance(segment, Segment):
            raise TypeError("segments must contain Segment instances")
        if current or rows:
            if segment.split != observed_split:
                raise ValueError("cannot mix data splits")
        else:
            observed_split = segment.split
        if segment.length > context_length:
            raise ValueError("segment exceeds row context; chunk first")
        if current and (not pack or length + segment.length > context_length):
            rows.append(PackedRow(tuple(current)))
            current, length = [], 0
        current.append(segment)
        length += segment.length
    if current:
        rows.append(PackedRow(tuple(current)))
    if not rows:
        raise ValueError("at least one segment is required")
    return tuple(rows)


@dataclass(frozen=True)
class PackedDataset(Dataset[PackedRow]):
    """A teaching Dataset indexed in memory, whose records cannot be changed."""

    rows: tuple[PackedRow, ...]
    vocab_size: int
    context_length: int
    split: str | None
    chunk_length: int | None = None

    def __post_init__(self) -> None:
        _check_vocab(self.vocab_size)
        _positive_int(self.context_length, "context_length")
        if self.chunk_length is None:
            object.__setattr__(self, "chunk_length", self.context_length)
        _positive_int(self.chunk_length, "chunk_length")
        if self.chunk_length > self.context_length:
            raise ValueError("chunk_length must not exceed context_length")
        _check_split(self.split)
        if type(self.rows) is not tuple or not self.rows:
            raise ValueError("dataset requires immutable nonempty rows")
        # check that each document is covered in order, and that the end of each segment meets the start of the next.
        completed: set[str] = set()
        prev: Segment | None = None
        for row in self.rows:
            if not isinstance(row, PackedRow):
                raise TypeError("dataset rows must be PackedRow instances")
            if row.length > self.context_length or row.split != self.split:
                raise ValueError("row context or split mismatch")
            for seg in row.segments:
                if seg.length > self.chunk_length:
                    raise ValueError("segment exceeds chunk_length")
                if any(i >= self.vocab_size for i in seg.input_ids + seg.labels):
                    raise ValueError("segment contains token outside vocabulary")
                if prev is None or prev.doc_id != seg.doc_id:
                    if prev is not None and not prev.is_final:
                        raise ValueError("document target coverage incomplete")
                    if seg.doc_id in completed or seg.offset != 0:
                        raise ValueError("document repeated or missing initial segment")
                else:
                    if prev.is_final or seg.offset != prev.offset + prev.length:
                        raise ValueError("document offsets overlap or leave a gap")
                    if seg.doc_target_count != prev.doc_target_count:
                        raise ValueError("document target count changed")
                    if seg.input_ids[0] != prev.labels[-1]:
                        raise ValueError("original next-token shift broke at chunk boundary")
                if seg.is_final:
                    completed.add(seg.doc_id)
                elif seg.length != self.chunk_length:
                    raise ValueError("nonfinal chunk must fill chunk_length")
                prev = seg
        if prev is None or not prev.is_final:
            raise ValueError("document target coverage incomplete")

    @property
    def target_count(self) -> int:
        return sum(row.length for row in self.rows)

    @property
    def segment_count(self) -> int:
        return sum(len(row.segments) for row in self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> PackedRow:
        return self.rows[index]


def build_packed_dataset(data: FrozenData, split: str, *, context_length: int,
                         chunk_length: int | None = None, pack: bool = True) -> PackedDataset:
    """Use one split of the CH04 contract; no refit and no mixing of splits."""
    if not isinstance(data, FrozenData):
        raise TypeError("expected FrozenData from load_frozen_data")
    _check_split(split)
    if split is None:
        raise ValueError("dataset requires a named frozen split")
    if not isinstance(data.tokenizer, ByteBPETokenizer):
        raise TypeError("expected ByteBPETokenizer")
    _positive_int(context_length, "context_length")
    if chunk_length is None:
        chunk_length = context_length
    _positive_int(chunk_length, "chunk_length")
    if chunk_length > context_length:
        raise ValueError("chunk_length must not exceed context_length")
    # we check for no overlap by ID, exact text and group; we do not tokenize the other splits.
    validate_splits(data.splits)
    segments: list[Segment] = []
    v = data.tokenizer.vocab_size
    for doc in data.splits[split]:
        segments.extend(chunk_content_ids(doc.id, data.tokenizer.encode(doc.text),
                                         vocab_size=v, chunk_length=chunk_length,
                                         split=split))
    rows = pack_segments(segments, context_length=context_length, pack=pack)
    return PackedDataset(rows, v, context_length, split, chunk_length)


@dataclass(frozen=True)
class PackedBatch:
    """Five [B,T] tensors, lengths:[B], and the original records for review."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    valid_mask: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    lengths: torch.Tensor
    vocab_size: int
    rows: tuple[PackedRow, ...]
    split: str | None = None

    @property
    def target_count(self) -> int:
        return sum(row.length for row in self.rows)

    def to(self, device: str | torch.device) -> PackedBatch:
        result = PackedBatch(
            self.input_ids.to(device=device), self.labels.to(device=device),
            self.valid_mask.to(device=device), self.segment_ids.to(device=device),
            self.position_ids.to(device=device), self.lengths.to(device=device),
            self.vocab_size, self.rows, self.split,
        )
        validate_packed_batch(result)
        return result


def _expected_rows(rows: tuple[PackedRow, ...], t: int, vocab_size: int,
                   split: str | None) -> tuple[list, list, list, list, list, list]:
    _check_vocab(vocab_size)
    _check_split(split)
    if type(rows) is not tuple or not rows:
        raise ValueError("batch must contain a nonempty tuple of rows")
    xs, ys, masks, ss, ps, lengths = [], [], [], [], [], []
    # we reject repeated coverage within the batch, even if it comes from two different rows.
    ranges: dict[str, list[tuple[int, int, int]]] = {}
    for row in rows:
        if not isinstance(row, PackedRow) or row.split != split:
            raise ValueError("row provenance or split mismatch")
        length = row.length
        if not 1 <= length <= t:
            raise ValueError("row length outside batch context")
        x, y, sids, pids = [], [], [], []
        for sid, seg in enumerate(row.segments):
            if any(i >= vocab_size for i in seg.input_ids + seg.labels):
                raise ValueError("segment contains unknown token ID")
            x.extend(seg.input_ids)
            y.extend(seg.labels)
            sids.extend([sid] * seg.length)
            pids.extend(range(seg.length))
            ranges.setdefault(seg.doc_id, []).append(
                (seg.offset, seg.offset + seg.length, seg.doc_target_count))
        pad = t - length
        xs.append(x + [PAD] * pad)
        ys.append(y + [IGNORE_INDEX] * pad)
        masks.append([True] * length + [False] * pad)
        ss.append(sids + [PAD_SEGMENT] * pad)
        ps.append(pids + [PAD_POSITION] * pad)
        lengths.append(length)
    for intervals in ranges.values():
        intervals.sort()
        if len({total for _, _, total in intervals}) != 1:
            raise ValueError("inconsistent target count for same document")
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("overlapping or duplicate document target ranges")
    if max(lengths) != t:
        raise ValueError("batch T must equal max(row lengths)")
    return xs, ys, masks, ss, ps, lengths


def collate_packed_rows(rows: Iterable[PackedRow], *, vocab_size: int,
                        max_context: int, split: str | None = None) -> PackedBatch:
    """Right padding up to the largest row in the batch; no [B,T,T] mask is built here."""
    _positive_int(max_context, "max_context")
    records = tuple(rows)
    if not records or not all(isinstance(r, PackedRow) for r in records):
        raise ValueError("collator requires nonempty PackedRow iterable")
    if split is None:
        split = records[0].split
    t = max(r.length for r in records)
    if t > max_context:
        raise ValueError("row exceeds max_context")
    xs, ys, masks, ss, ps, lengths = _expected_rows(records, t, vocab_size, split)
    result = PackedBatch(torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long),
                         torch.tensor(masks, dtype=torch.bool), torch.tensor(ss, dtype=torch.long),
                         torch.tensor(ps, dtype=torch.long), torch.tensor(lengths, dtype=torch.long),
                         vocab_size, records, split)
    validate_packed_batch(result, max_context=max_context)
    return result


def validate_packed_batch(batch: PackedBatch, *, max_context: int | None = None) -> None:
    """Derive the batch again from the metadata, to prevent swapping the target, the position or the split."""
    if not isinstance(batch, PackedBatch):
        raise TypeError("expected PackedBatch")
    if max_context is not None:
        _positive_int(max_context, "max_context")
    fields = (batch.input_ids, batch.labels, batch.valid_mask,
              batch.segment_ids, batch.position_ids, batch.lengths)
    if not all(isinstance(z, torch.Tensor) for z in fields):
        raise TypeError("batch fields must be tensors")
    if any(z.layout != torch.strided or z.device.type == "meta" for z in fields):
        raise ValueError("batch tensors must be materialized dense tensors")
    x = batch.input_ids
    if x.ndim != 2 or x.numel() == 0:
        raise ValueError("input_ids must have nonempty [B,T] shape")
    b, t = x.shape
    if any(z.shape != x.shape for z in fields[1:5]) or batch.lengths.shape != (b,):
        raise ValueError("incompatible batch tensor shapes")
    if max_context is not None and t > max_context:
        raise ValueError("batch exceeds max_context")
    if any(z.device != x.device for z in fields):
        raise ValueError("all batch tensors must share a device")
    for z, expected_dtype in zip(fields, (torch.long, torch.long, torch.bool,
                                           torch.long, torch.long, torch.long)):
        if z.dtype != expected_dtype:
            raise TypeError("incorrect batch tensor dtype")
    if len(batch.rows) != b:
        raise ValueError("row provenance count must match B")
    expected = _expected_rows(batch.rows, t, batch.vocab_size, batch.split)
    for name, z, exp in zip(("input_ids", "labels", "valid_mask", "segment_ids",
                              "position_ids", "lengths"), fields, expected):
        reference = torch.tensor(exp, dtype=z.dtype, device=z.device)
        if not torch.equal(z, reference):
            raise ValueError(f"{name} contradicts row provenance or padding")


class SlotBatchSampler(Sampler[list[int]]):
    """A budget of B*max(row lengths), not the sum of the targets; no drop_last."""

    def __init__(self, dataset: PackedDataset, *, max_slots: int,
                 max_batch_size: int, seed: int = 2026, epoch: int = 0,
                 shuffle: bool = True) -> None:
        if not isinstance(dataset, PackedDataset):
            raise TypeError("expected PackedDataset")
        _positive_int(max_slots, "max_slots")
        _positive_int(max_batch_size, "max_batch_size")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        _nonnegative_int(epoch, "epoch")
        if type(shuffle) is not bool:
            raise ValueError("shuffle must be boolean")
        if any(row.length > max_slots for row in dataset.rows):
            raise ValueError("one row exceeds max_slots; no row can be dropped")
        self.dataset = dataset
        self.max_slots = max_slots
        self.max_batch_size = max_batch_size
        self.seed = seed
        self.epoch = epoch
        self.shuffle = shuffle
        self._schedule = self._build_schedule()

    def _build_schedule(self) -> tuple[tuple[int, ...], ...]:
        order = list(range(len(self.dataset)))
        if self.shuffle:
            # no change to the global RNG state; we derive the epoch's seed from the (seed,epoch) pair.
            local = int.from_bytes(sha256(f"{self.seed}:{self.epoch}".encode("ascii")).digest(), "big")
            random.Random(local).shuffle(order)
        groups: list[tuple[int, ...]] = []
        current: list[int] = []
        max_len = 0
        for idx in order:
            length = self.dataset[idx].length
            new_max = max(max_len, length)
            if current and (len(current) + 1 > self.max_batch_size or
                            (len(current) + 1) * new_max > self.max_slots):
                groups.append(tuple(current))
                current, max_len = [], 0
            current.append(idx)
            max_len = max(max_len, length)
        if current:
            groups.append(tuple(current))
        return tuple(groups)

    @property
    def schedule(self) -> tuple[tuple[int, ...], ...]:
        return self._schedule

    def __iter__(self) -> Iterator[list[int]]:
        return (list(batch) for batch in self._schedule)

    def __len__(self) -> int:
        return len(self._schedule)


def make_packed_loader(dataset: PackedDataset, *, max_slots: int,
                       max_batch_size: int, seed: int = 2026, epoch: int = 0,
                       shuffle: bool = True, num_workers: int = 0) -> DataLoader:
    """A DataLoader on CPU, with a schedule derived from the epoch and without dropping the tail of the batches."""
    _nonnegative_int(num_workers, "num_workers")
    sampler = SlotBatchSampler(dataset, max_slots=max_slots,
                               max_batch_size=max_batch_size, seed=seed,
                               epoch=epoch, shuffle=shuffle)
    collator = partial(collate_packed_rows, vocab_size=dataset.vocab_size,
                       max_context=dataset.context_length, split=dataset.split)
    # even building PyTorch's iterator uses a local generator for the workers' seeds.
    local = int.from_bytes(sha256(f"workers:{seed}:{epoch}".encode("ascii")).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(local)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
                      num_workers=num_workers, generator=generator)
