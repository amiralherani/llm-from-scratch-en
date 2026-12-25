"""Building PyTorch batches for the frozen tokenizer and next-token learning (CH03)."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch

from .tokenizer import ByteBPETokenizer

IGNORE_INDEX = -100
CH02_TOKENIZER_SHA256 = "0da3c56f7b1f6990a00a3b5a0eb016caaca6052ccf47f273b4f6a087be7308a1"
CH02_VOCAB_SIZE = 768
DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "artifacts/tokenizer_ch02.json"


def _check_vocab_size(vocab_size: int) -> None:
    if type(vocab_size) is not int or not (
        ByteBPETokenizer.BASE_VOCAB_SIZE <= vocab_size <= torch.iinfo(torch.long).max
    ):
        raise ValueError("vocab_size must be an integer >= base vocabulary and fit int64")


def _check_context(max_context: int) -> None:
    if type(max_context) is not int or max_context <= 0:
        raise ValueError("max_context must be a positive integer")


def load_frozen_tokenizer(
    path: str | Path = DEFAULT_TOKENIZER_PATH,
    *,
    expected_sha256: str = CH02_TOKENIZER_SHA256,
    expected_vocab_size: int = CH02_VOCAB_SIZE,
) -> ByteBPETokenizer:
    """Check the CH02 tokenizer's fingerprint and size, then load the rules without retraining."""
    _check_vocab_size(expected_vocab_size)
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("frozen tokenizer SHA-256 mismatch")
    # we load a copy of the very bytes whose fingerprint we checked, not a second read of the source.
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "verified_tokenizer.json"
        snapshot.write_bytes(data)
        tokenizer = ByteBPETokenizer.load(snapshot)
    if tokenizer.vocab_size != expected_vocab_size:
        raise ValueError("frozen tokenizer vocabulary size mismatch")
    return tokenizer


@dataclass(frozen=True)
class NextTokenBatch:
    """A next-token learning batch; all the tensors on the same device.

    input_ids/labels/valid_mask: [B,T]; lengths: [B]; V: the real vocabulary size.
    True in the mask means a valid position for the input and for computing its target's loss.
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    valid_mask: torch.Tensor
    lengths: torch.Tensor
    vocab_size: int

    def to(self, device: str | torch.device) -> NextTokenBatch:
        result = NextTokenBatch(
            input_ids=self.input_ids.to(device=device),
            labels=self.labels.to(device=device),
            valid_mask=self.valid_mask.to(device=device),
            lengths=self.lengths.to(device=device),
            vocab_size=self.vocab_size,
        )
        validate_batch(result)
        return result


def validate_batch(batch: NextTokenBatch, *, max_context: int | None = None) -> None:
    """Check the contract of shapes, types, content and shift directly; raise an error when it is broken."""
    if not isinstance(batch, NextTokenBatch):
        raise TypeError("expected a NextTokenBatch")
    _check_vocab_size(batch.vocab_size)
    if max_context is not None:
        _check_context(max_context)

    x, y, mask, lengths = batch.input_ids, batch.labels, batch.valid_mask, batch.lengths
    if not all(isinstance(t, torch.Tensor) for t in (x, y, mask, lengths)):
        raise TypeError("batch fields must be PyTorch tensors")
    if x.ndim != 2 or x.shape != y.shape or x.shape != mask.shape:
        raise ValueError("input_ids, labels and valid_mask must have the same shape [B,T]")
    b, t = x.shape
    if b <= 0 or t <= 0 or lengths.shape != (b,):
        raise ValueError("batch must be nonempty and lengths must have shape [B]")
    if max_context is not None and t > max_context:
        raise ValueError("batch exceeds max_context")
    if x.dtype != torch.long or y.dtype != torch.long or lengths.dtype != torch.long:
        raise TypeError("input_ids, labels and lengths must be torch.long")
    if mask.dtype != torch.bool:
        raise TypeError("valid_mask must be torch.bool")
    if any(z.device != x.device for z in (y, mask, lengths)):
        raise ValueError("all batch tensors must have the same device")

    if ((lengths < 1) | (lengths > t)).any().item() or lengths.max().item() != t:
        raise ValueError("each length must be valid and max(lengths) must equal T")
    positions = torch.arange(t, dtype=torch.long, device=x.device).unsqueeze(0)
    expected_mask = positions < lengths.unsqueeze(1)
    if not torch.equal(mask, expected_mask):
        raise ValueError("valid_mask must match lengths and use contiguous right padding")

    pad, bos, eos = (
        ByteBPETokenizer.PAD_ID, ByteBPETokenizer.BOS_ID, ByteBPETokenizer.EOS_ID
    )
    if ((x < 0) | (x >= batch.vocab_size)).any().item():
        raise ValueError("unknown input token ID")
    if (x[~mask] != pad).any().item() or (y[~mask] != IGNORE_INDEX).any().item():
        raise ValueError("padding must use PAD inputs and ignored labels")
    targets = y[mask]
    if ((targets < 0) | (targets >= batch.vocab_size)).any().item():
        raise ValueError("unknown valid target token ID")
    if (x[:, 0] != bos).any().item():
        raise ValueError("every row must start with BOS")
    # content tokens alone in the input after BOS, before the padding.
    content_inputs = x[:, 1:][mask[:, 1:]]
    if ((content_inputs == pad) | (content_inputs == bos) | (content_inputs == eos)).any().item():
        raise ValueError("special token inside valid input content")
    if ((targets == pad) | (targets == bos)).any().item():
        raise ValueError("PAD and BOS must never be valid targets")
    final_positions = lengths.unsqueeze(1) - 1
    expected_eos = positions == final_positions
    observed_eos = (y == eos) & mask
    if not torch.equal(expected_eos, observed_eos):
        raise ValueError("each sequence must supervise EOS exactly as its final valid label")
    # at position j>0 the input token equals the target of the previous position in the same sequence.
    shifted_mask = mask[:, 1:]
    if not torch.equal(x[:, 1:][shifted_mask], y[:, :-1][shifted_mask]):
        raise ValueError("labels must be shifted by one token relative to inputs")


def collate_content_ids(
    content_sequences: Iterable[Iterable[int]],
    *,
    vocab_size: int,
    max_context: int,
    device: str | torch.device = "cpu",
) -> NextTokenBatch:
    """Gather the content sequences with BOS and EOS; reject an excess length without silent truncation.

    max_context is the model's input length, that is len(content)+1 after the target shift.
    """
    _check_vocab_size(vocab_size)
    _check_context(max_context)
    if isinstance(content_sequences, (str, bytes, bytearray)):
        raise TypeError("content_sequences must be an iterable of sequences of integer IDs")
    rows: list[list[int]] = []
    for sequence in content_sequences:
        if isinstance(sequence, (str, bytes, bytearray)):
            raise TypeError("each content sequence must contain integer IDs")
        row = list(sequence)
        if len(row) + 1 > max_context:
            raise ValueError("document exceeds max_context; no truncation is performed")
        for token_id in row:
            if type(token_id) is not int or not 0 <= token_id < vocab_size:
                raise ValueError("content contains an unknown or noninteger token ID")
            if token_id in ByteBPETokenizer.SPECIAL_IDS:
                raise ValueError("content sequences must not include PAD, BOS or EOS")
        rows.append(row)
    if not rows:
        raise ValueError("at least one document is required")

    lengths = [len(row) + 1 for row in rows]
    t = max(lengths)
    pad, bos, eos = (
        ByteBPETokenizer.PAD_ID, ByteBPETokenizer.BOS_ID, ByteBPETokenizer.EOS_ID
    )
    # x=[BOS]+u, y=u+[EOS], and do not link a target inside another document.
    x_rows, y_rows, mask_rows = [], [], []
    for row, length in zip(rows, lengths):
        n_pad = t - length
        x_rows.append([bos, *row] + [pad] * n_pad)
        y_rows.append([*row, eos] + [IGNORE_INDEX] * n_pad)
        mask_rows.append([True] * length + [False] * n_pad)
    batch = NextTokenBatch(
        input_ids=torch.tensor(x_rows, dtype=torch.long, device=device),
        labels=torch.tensor(y_rows, dtype=torch.long, device=device),
        valid_mask=torch.tensor(mask_rows, dtype=torch.bool, device=device),
        lengths=torch.tensor(lengths, dtype=torch.long, device=device),
        vocab_size=vocab_size,
    )
    validate_batch(batch, max_context=max_context)
    return batch


def make_next_token_batch(
    tokenizer: ByteBPETokenizer,
    texts: Iterable[str],
    *,
    max_context: int,
    device: str | torch.device = "cpu",
) -> NextTokenBatch:
    """Encode the documents the caller chose, without fit or mixing the data splits."""
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("expected a ByteBPETokenizer")
    if isinstance(texts, (str, bytes, bytearray)):
        raise TypeError("texts must be an iterable of documents, not one string")
    content = (tokenizer.encode(text) for text in texts)
    return collate_content_ids(
        content, vocab_size=tokenizer.vocab_size, max_context=max_context, device=device
    )
