"""CH23: evaluating the held-out test; an interface separate from CH22's train/val.

This path runs only after the chosen checkpoint is fixed. No optimizer and no update.
It is designed for the small teaching test set; it keeps the batches to complete the check of
document coverage before the first forward, and does not load logits for the whole set.
The real held-out split and the selection path are fixed by the CH23 script and the data contract.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sized
from dataclasses import dataclass
from hashlib import sha256
import json
import math

import torch
from torch.nn import functional as F

from .corpus import LANGUAGES
from .packed_data import PackedBatch, PackedDataset
from .packed_decoder import PackedDecoderLM
from .pretrain_steps import (
    _batch, _consume_rows, _finite_params, _preflight_batches,
    _row_budget, _temporary_mode,
)
from .tensor_batch import IGNORE_INDEX
from .tokenizer import ByteBPETokenizer
from .training_diagnostics import ContentBPB, TokenMetrics, _fingerprint, _int


@dataclass(frozen=True)
class HeldoutEvaluationMetrics(TokenMetrics):
    """Metrics in the same units as CH22; no tag other than test is accepted."""

    split: str
    batches: int
    by_language: dict[str, TokenMetrics]
    fingerprint: str
    content_bpb: ContentBPB

    def __post_init__(self):
        super().__post_init__()
        if type(self.split) is not str or self.split != "test":
            raise ValueError("heldout metrics require split='test'")
        _int(self.batches, "batches", minimum=1)
        if (type(self.by_language) is not dict or not self.by_language
                or any(k not in LANGUAGES or not isinstance(m, TokenMetrics)
                       for k, m in self.by_language.items())):
            raise ValueError("invalid or empty language metrics")
        if sum(m.target_count for m in self.by_language.values()) != self.target_count:
            raise ValueError("language target counts do not add up")
        if not math.isclose(math.fsum(m.sum_nll for m in self.by_language.values()),
                            self.sum_nll, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("language NLL totals do not add up")
        if (type(self.fingerprint) is not str or len(self.fingerprint) != 64
                or any(c not in "0123456789abcdef" for c in self.fingerprint)):
            raise ValueError("fingerprint must be a lowercase SHA-256 hex string")
        if (not isinstance(self.content_bpb, ContentBPB)
                or self.content_bpb.content_target_count >= self.target_count
                or self.content_bpb.sum_nll > self.sum_nll):
            raise ValueError("invalid content-only BPB metrics")


def _validate_model(model: PackedDecoderLM):
    # evaluation also works if all the parameters are frozen (requires_grad=False).
    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected PackedDecoderLM")
    params = tuple(model.parameters())
    device, dtype = params[0].device, params[0].dtype
    if device.type == "meta" or dtype not in (torch.float32, torch.float64):
        raise ValueError("heldout requires materialized FP32/FP64 model")
    if any(p.device != device or p.dtype != dtype or p.layout != torch.strided
           for p in params):
        raise ValueError("all parameters must use same dense device and dtype")
    if torch.is_autocast_enabled(device.type):
        raise RuntimeError("disable autocast for heldout evaluation")
    _finite_params(params)


def _validate_docs(doc_languages, doc_texts, tokenizer, model):
    if not isinstance(doc_languages, Mapping) or not isinstance(doc_texts, Mapping):
        raise TypeError("heldout requires mappings for document languages and texts")
    languages, texts = dict(doc_languages), dict(doc_texts)
    if not languages or any(
            type(k) is not str or not k.strip() or
            type(v) is not str or v not in LANGUAGES for k, v in languages.items()):
        raise ValueError("document IDs and languages must be nonempty and valid")
    if not texts or any(
            type(k) is not str or not k.strip() or type(v) is not str or not v
            for k, v in texts.items()):
        raise ValueError("document IDs and texts must be nonempty")
    if set(languages) != set(texts):
        raise ValueError("document language/text ID sets must match exactly")
    if not isinstance(tokenizer, ByteBPETokenizer) or tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("heldout requires a matching tokenizer")
    if model.config.binding_mode == "frozen":
        # we restore the legal save representation; an equal vocabulary size does not prove equal merge rules.
        payload = {
            "format": tokenizer.FORMAT,
            "version": tokenizer.VERSION,
            "special_tokens": {"pad": tokenizer.PAD_ID, "bos": tokenizer.BOS_ID,
                               "eos": tokenizer.EOS_ID},
            "vocab_size": tokenizer.vocab_size,
            "merges": tokenizer.merges,
        }
        raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
               + "\n").encode("utf-8")
        if sha256(raw).hexdigest() != model.config.tokenizer_sha256:
            raise ValueError("frozen tokenizer SHA-256 mismatch (canonical serialization)")
    return languages, texts


@torch.no_grad()
def evaluate_heldout(model: PackedDecoderLM, batches: Iterable[PackedBatch], *,
                     doc_languages: Mapping[str, str], doc_texts: Mapping[str, str],
                     tokenizer: ByteBPETokenizer) -> HeldoutEvaluationMetrics:
    """Split the test set only; [B,T,V] -> losses [B,T], then S/N.

    Every document and segment must be matched once, and the text with its original tokens.
    BPB is computed for the content only, and EOS enters NLL/PPL and the language split.
    """
    split = "test"
    _validate_model(model)
    languages, texts = _validate_docs(doc_languages, doc_texts, tokenizer, model)
    _preflight_batches(batches, split, model)
    expected_batches = len(batches) if isinstance(batches, Sized) else None
    remaining = _row_budget(batches)
    records = defaultdict(list)
    verified_batches, target_count, content_count = [], 0, 0

    # the coverage check first: no forward on a wrong split, or on a missing/repeated document.
    for batch in batches:
        _batch(batch, model, split)
        _consume_rows(remaining, batch)
        for row in batch.rows:
            for seg in row.segments:
                if seg.doc_id not in texts:
                    raise ValueError(f"foreign heldout document {seg.doc_id!r}")
                records[seg.doc_id].append(seg)
                target_count += seg.length
                content_count += seg.length - int(seg.is_final)
        verified_batches.append(batch)
    if not target_count:
        raise ValueError("empty heldout split")
    if expected_batches is not None and len(verified_batches) != expected_batches:
        raise RuntimeError("heldout iterable disagrees with len()")
    if remaining:
        raise RuntimeError("heldout loader omitted dataset rows")
    if (isinstance(getattr(batches, "dataset", None), PackedDataset) and
            target_count != batches.dataset.target_count):
        raise RuntimeError("heldout target count disagrees with dataset")
    if set(records) != set(texts):
        raise ValueError("heldout did not cover supplied document ID set")
    fingerprint, utf8_bytes = _fingerprint(split, records, languages, texts, tokenizer)
    if content_count != target_count - len(records):
        raise RuntimeError("content count disagrees with EOS-excluded target count")

    # an iterable may reuse a mutable tensor after yield; check the set
    # kept again before any forward, so we do not pass a tensor that changed during the gathering.
    for batch in verified_batches:
        _batch(batch, model, split)

    # a fixed evaluation; we sum the targets, not the means of unequal batches.
    sums, content_sums = [], []
    language_sums = defaultdict(list)
    language_counts = Counter()
    with _temporary_mode(model, training=False):
        for batch in verified_batches:
            logits = model.forward_batch(batch)
            if (not isinstance(logits, torch.Tensor) or
                    tuple(logits.shape) != (*batch.labels.shape, model.config.vocab_size) or
                    logits.device != batch.labels.device or
                    logits.dtype not in (torch.float32, torch.float64) or
                    logits.layout != torch.strided):
                raise ValueError("expected dense FP32/FP64 logits [B,T,V]")
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("nonfinite heldout logits")
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1),
                ignore_index=IGNORE_INDEX, reduction="none",
            ).reshape_as(batch.labels)
            if not torch.isfinite(losses).all().item() or (losses < 0).any().item():
                raise FloatingPointError("nonfinite or negative heldout NLL")
            # we keep no logits map; only the FP64 losses of each target on the host.
            for row, values in zip(batch.rows, losses.double().cpu().tolist()):
                offset = 0
                for seg in row.segments:
                    terms = values[offset:offset + seg.length]
                    total = math.fsum(terms)
                    sums.append(total)
                    category = languages[seg.doc_id]
                    language_sums[category].append(total)
                    language_counts[category] += seg.length
                    content_sums.append(math.fsum(terms[:-1] if seg.is_final else terms))
                    offset += seg.length

    breakdown = {lang: TokenMetrics(language_counts[lang], math.fsum(language_sums[lang]))
                 for lang in sorted(language_counts)}
    bpb = ContentBPB(content_count, utf8_bytes, math.fsum(content_sums))
    return HeldoutEvaluationMetrics(target_count, math.fsum(sums), split,
                                    len(verified_batches), breakdown, fingerprint, bpb)
