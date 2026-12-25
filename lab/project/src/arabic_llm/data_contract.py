"""The frozen data contract of the first stage; no training and no truncation."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Iterator
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING

from .corpus import Document, SPLIT_NAMES, read_corpus, validate_splits
from .tokenizer import ByteBPETokenizer

if TYPE_CHECKING:
    from .tensor_batch import NextTokenBatch

CONTRACT_SHA256 = "c2ec6bf14083aa42b80bb01e0a058d51bc1cd44249d4617506fb09e5ce2953a7"
DEFAULT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FrozenData:
    """The approved documents, the tokenizer, and the fingerprints that were actually checked."""

    splits: Mapping[str, tuple[Document, ...]]
    tokenizer: ByteBPETokenizer
    hashes: Mapping[str, str]


def load_frozen_data(root: str | Path = DEFAULT_ROOT) -> FrozenData:
    """Check the CH04 contract and the very bytes it will read, then check the split."""
    root = Path(root)
    contract_bytes = (root / "configs/data/ch04.json").read_bytes()
    if sha256(contract_bytes).hexdigest() != CONTRACT_SHA256:
        raise ValueError("frozen data contract SHA-256 mismatch")
    contract = json.loads(contract_bytes)
    hashes = contract["sha256"]
    with TemporaryDirectory() as directory:
        snapshot = Path(directory)
        for relative, expected in hashes.items():
            raw = (root / relative).read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"frozen artifact SHA-256 mismatch: {relative}")
            destination = snapshot / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
        prepared = snapshot / "data/ch02/prepared"
        manifest = json.loads((prepared / "manifest.json").read_bytes())
        if (manifest["seed"] != contract["seed"]
            or manifest["split_policy"] != contract["split_policy"]
            or [manifest["ratios_percent"][name] for name in SPLIT_NAMES] != contract["ratios"]):
            raise ValueError("frozen manifest split settings mismatch")
        splits = {
            name: tuple(read_corpus(prepared / f"{name}.jsonl"))
            for name in SPLIT_NAMES
        }
        validate_splits(splits)
        if {s: len(docs) for s, docs in splits.items()} != contract["counts"]:
            raise ValueError("frozen split counts mismatch")
        original = {doc.id: doc for doc in read_corpus(snapshot / "data/ch02/corpus.jsonl")}
        combined = {doc.id: doc for docs in splits.values() for doc in docs}
        if combined != original:
            raise ValueError("frozen splits do not reconstruct original corpus")
        tokenizer = ByteBPETokenizer.load(snapshot / "artifacts/tokenizer_ch02.json")
        if tokenizer.vocab_size != 768:
            raise ValueError("frozen tokenizer vocabulary mismatch")
    return FrozenData(MappingProxyType(splits), tokenizer, MappingProxyType(hashes))


def _encoded_documents(tokenizer, documents, context_length):
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("expected a ByteBPETokenizer")
    if type(context_length) is not int or context_length < 1:
        raise ValueError("context_length must be a positive integer")
    docs = tuple(documents)
    if not docs or not all(isinstance(d, Document) for d in docs):
        raise ValueError("expected nonempty iterable of Document")
    if len({d.id for d in docs}) != len(docs):
        raise ValueError("duplicate document IDs")
    return [(d.id, tokenizer.encode(d.text)) for d in docs]


def split_stats(
    tokenizer: ByteBPETokenizer,
    documents: Iterable[Document],
    *,
    context_length: int,
) -> dict:
    """Prediction targets = the number of content tokens + the EOS target, for each document."""
    encoded = _encoded_documents(tokenizer, documents, context_length)
    lengths = [len(ids) + 1 for _, ids in encoded]
    return {
        "documents": len(encoded),
        "content_tokens": sum(lengths) - len(encoded),
        "target_tokens": sum(lengths),
        "min_targets": min(lengths),
        "max_targets": max(lengths),
        "over_context_ids": [
            doc_id for (doc_id, _), length in zip(encoded, lengths)
            if length > context_length
        ],
    }


def iter_document_batches(
    tokenizer: ByteBPETokenizer,
    documents: Iterable[Document],
    *,
    batch_size: int,
    max_context: int,
    device: str = "cpu",
) -> Iterator[NextTokenBatch]:
    """Batches in input order, without joining two documents; reject an excess length before the first batch.

    A teaching implementation for a small set only: it keeps a split's IDs in memory.
    The chapter on batch loading will offer a scalable mechanism.
    """
    from .tensor_batch import collate_content_ids

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    encoded = _encoded_documents(tokenizer, documents, max_context)
    over = [doc_id for doc_id, ids in encoded if len(ids) + 1 > max_context]
    if over:
        raise ValueError(f"documents exceed max_context; no truncation: {over}")
    for start in range(0, len(encoded), batch_size):
        yield collate_content_ids(
            [ids for _, ids in encoded[start:start + batch_size]],
            vocab_size=tokenizer.vocab_size,
            max_context=max_context,
            device=device,
        )
