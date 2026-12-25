"""CH22: a fixed evaluation and diagnosis that does not change the weights or touch test.

NLL weighted by the targets, not the batches. The warnings are descriptive and do not stop training.
The language tag is attributed to the document as declared, not to each token.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sized
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math

import torch
from torch.nn import functional as F

from .accumulation import WindowMetrics
from .corpus import LANGUAGES
from .packed_data import PackedBatch, PackedDataset, Segment
from .packed_decoder import PackedDecoderLM
from .pretrain_steps import (
    _batch, _consume_rows, _finite_params, _parameters, _preflight_batches,
    _row_budget, _temporary_mode,
)
from .tensor_batch import IGNORE_INDEX
from .tokenizer import ByteBPETokenizer


def _int(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _real(value, name, *, positive=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and (
            value > 0 if positive else value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _ppl(mean):
    try:
        result = math.exp(mean)
    except OverflowError as exc:
        raise FloatingPointError("perplexity overflow; inspect NLL instead") from exc
    if not math.isfinite(result):
        raise FloatingPointError("nonfinite perplexity")
    return result


def _check_split(split):
    if type(split) is not str or split not in ("train", "val"):
        raise ValueError("diagnostics accept only train or val, not test")


@dataclass(frozen=True)
class TokenMetrics:
    target_count: int
    sum_nll: float
    mean_nll: float = field(init=False)
    perplexity: float = field(init=False)

    def __post_init__(self):
        n = _int(self.target_count, "target_count", minimum=1)
        total = _real(self.sum_nll, "sum_nll")
        object.__setattr__(self, "sum_nll", total)
        object.__setattr__(self, "mean_nll", total / n)
        object.__setattr__(self, "perplexity", _ppl(total / n))


@dataclass(frozen=True)
class ContentBPB:
    content_target_count: int
    utf8_bytes: int
    sum_nll: float
    bits_per_byte: float = field(init=False)

    def __post_init__(self):
        _int(self.content_target_count, "content_target_count", minimum=1)
        _int(self.utf8_bytes, "utf8_bytes", minimum=1)
        total = _real(self.sum_nll, "content NLL sum")
        value = total / self.utf8_bytes / math.log(2)
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite BPB")
        object.__setattr__(self, "bits_per_byte", value)


@dataclass(frozen=True)
class EvaluationMetrics(TokenMetrics):
    split: str
    batches: int
    by_language: dict[str, TokenMetrics]
    fingerprint: str
    content_bpb: ContentBPB | None = None

    def __post_init__(self):
        super().__post_init__()
        _check_split(self.split)
        _int(self.batches, "batches", minimum=1)
        if type(self.by_language) is not dict:
            raise TypeError("by_language must be a dictionary")
        if any(k not in LANGUAGES or not isinstance(m, TokenMetrics)
               for k, m in self.by_language.items()):
            raise ValueError("invalid language metrics")
        if self.by_language:
            if sum(m.target_count for m in self.by_language.values()) != self.target_count:
                raise ValueError("language target counts do not add up")
            if not math.isclose(math.fsum(m.sum_nll for m in self.by_language.values()),
                                self.sum_nll, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("language NLL totals do not add up")
        if (type(self.fingerprint) is not str or len(self.fingerprint) != 64 or
                any(c not in "0123456789abcdef" for c in self.fingerprint)):
            raise ValueError("fingerprint must be a lowercase SHA-256 hex string")
        if self.content_bpb is not None and (
                not isinstance(self.content_bpb, ContentBPB) or
                self.content_bpb.content_target_count >= self.target_count or
                self.content_bpb.sum_nll > self.sum_nll):
            raise ValueError("invalid content-only BPB metrics")


def _fingerprint(split, records, languages, texts, tokenizer):
    """A fingerprint independent of the batch order; it changes if the segment/text limits change."""
    digest = sha256()
    digest.update((split + "\n").encode("utf-8"))
    utf8_bytes = 0
    for doc_id in sorted(records):
        parts = sorted(records[doc_id], key=lambda s: s.offset)
        expected = 0
        previous: Segment | None = None
        for seg in parts:
            if (seg.offset != expected or seg.doc_target_count != parts[0].doc_target_count
                    or (previous is not None and previous.labels[-1] != seg.input_ids[0])):
                raise ValueError("evaluation repeated, omitted or altered document targets")
            payload = (doc_id, seg.offset, seg.doc_target_count, seg.input_ids, seg.labels,
                       None if languages is None else languages[doc_id])
            digest.update(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
            expected += seg.length
            previous = seg
        if expected != parts[0].doc_target_count:
            raise ValueError("evaluation omitted document tail")
        if texts is not None:
            labels = [i for seg in parts for i in seg.labels]
            content = labels[:-1]
            text = texts[doc_id]
            if (labels[-1] != tokenizer.EOS_ID or content != tokenizer.encode(text)
                    or tokenizer.decode(content) != text):
                raise ValueError("evaluation tokens do not conserve original document bytes")
            raw = text.encode("utf-8")
            digest.update(sha256(raw).digest())
            utf8_bytes += len(raw)
    return digest.hexdigest(), utf8_bytes


@torch.no_grad()
def evaluate_split(model: PackedDecoderLM, batches: Iterable[PackedBatch], split: str,
                   *, doc_languages: Mapping[str, str] | None = None,
                   doc_texts: Mapping[str, str] | None = None,
                   tokenizer: ByteBPETokenizer | None = None) -> EvaluationMetrics:
    """A fixed measurement at the original weights' precision. logits [B,T,V] -> NLL [B,T].

    We check that the documents are complete once; doc_languages and doc_texts set
    exactly the expected set of documents. BPB is for the content only, without EOS, after checking
    the rebuilding of the tokens and the UTF-8 bytes of the original text. It uses the same forward.
    """
    _check_split(split)
    _parameters(model)
    _finite_params(model.parameters())
    if doc_languages is not None:
        if not isinstance(doc_languages, Mapping):
            raise TypeError("doc_languages must map document IDs to language tags")
        doc_languages = dict(doc_languages)
        if not doc_languages or any(type(k) is not str or not k.strip() or
                type(v) is not str or v not in LANGUAGES for k, v in doc_languages.items()):
            raise ValueError("doc_languages requires nonblank IDs and known language tags")
    if doc_texts is not None:
        if not isinstance(doc_texts, Mapping):
            raise TypeError("doc_texts must be a mapping")
        doc_texts = dict(doc_texts)
        if not doc_texts or any(type(k) is not str or not k.strip() or
                type(v) is not str or not v for k, v in doc_texts.items()):
            raise ValueError("doc_texts requires nonblank IDs and nonempty texts")
        if not isinstance(tokenizer, ByteBPETokenizer) or tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("BPB requires the matching tokenizer")
    elif tokenizer is not None:
        raise ValueError("tokenizer without doc_texts cannot establish UTF-8 coverage")
    _preflight_batches(batches, split, model)
    remaining = _row_budget(batches)
    count = content_count = 0
    sums, content_sums = [], []
    language_sums = defaultdict(list)
    language_counts = Counter()
    records = defaultdict(list)
    n_batches = 0
    with _temporary_mode(model, training=False):
        for batch in batches:
            _batch(batch, model, split)
            _consume_rows(remaining, batch)
            logits = model.forward_batch(batch)
            if (not isinstance(logits, torch.Tensor) or
                    tuple(logits.shape) != (*batch.labels.shape, model.config.vocab_size) or
                    logits.device != batch.labels.device or
                    logits.dtype not in (torch.float32, torch.float64) or
                    logits.layout != torch.strided):
                raise ValueError("expected dense FP32/FP64 logits [B,T,V]")
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("nonfinite evaluation logits")
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1),
                ignore_index=IGNORE_INDEX, reduction="none",
            ).reshape_as(batch.labels)                         # [B,T]; PAD targets = 0
            if not torch.isfinite(losses).all().item() or (losses < 0).any().item():
                raise FloatingPointError("nonfinite or negative evaluation NLL")
            # we move only [B,T] once, not [B,T,V]; the sum in FP64 on the host.
            per_row = losses.double().cpu().tolist()
            for row, values in zip(batch.rows, per_row):
                offset = 0
                for seg in row.segments:
                    records[seg.doc_id].append(seg)
                    terms = values[offset:offset + seg.length]
                    segment_nll = math.fsum(terms)
                    count += seg.length
                    sums.append(segment_nll)
                    if doc_languages is not None:
                        if seg.doc_id not in doc_languages:
                            raise ValueError(f"missing language for document {seg.doc_id!r}")
                        category = doc_languages[seg.doc_id]
                        language_sums[category].append(segment_nll)
                        language_counts[category] += seg.length
                    if doc_texts is not None:
                        if seg.doc_id not in doc_texts:
                            raise ValueError(f"missing text for document {seg.doc_id!r}")
                        content = terms[:-1] if seg.is_final else terms
                        content_count += len(content)
                        content_sums.append(math.fsum(content))
                    offset += seg.length
            n_batches += 1
    if not count:
        raise ValueError("empty evaluation split")
    if isinstance(batches, Sized) and n_batches != len(batches):
        raise RuntimeError("evaluation iterable disagrees with len()")
    if remaining:
        raise RuntimeError("evaluation loader omitted dataset rows")
    if (isinstance(getattr(batches, "dataset", None), PackedDataset) and
            count != batches.dataset.target_count):
        raise RuntimeError("evaluation target count disagrees with dataset")
    for mapping in (doc_languages, doc_texts):
        if mapping is not None and set(records) != set(mapping):
            raise ValueError("evaluation did not cover the supplied document ID set")
    fingerprint, utf8_bytes = _fingerprint(split, records, doc_languages, doc_texts, tokenizer)
    breakdown = {
        language: TokenMetrics(language_counts[language], math.fsum(language_sums[language]))
        for language in sorted(language_counts)
    }
    content_bpb = None
    if doc_texts is not None:
        if content_count != count - len(records):
            raise RuntimeError("content count disagrees with EOS-excluded target count")
        content_bpb = ContentBPB(content_count, utf8_bytes, math.fsum(content_sums))
    return EvaluationMetrics(count, math.fsum(sums), split, n_batches, breakdown,
                             fingerprint, content_bpb)


@dataclass(frozen=True)
class WindowSummary:
    attempted_windows: int
    successful_updates: int
    skipped_windows: int
    target_count: int
    updated_target_count: int
    skipped_target_count: int
    sum_nll: float
    mean_nll: float | None
    perplexity: float | None
    processed_micro_batches: int
    micro_batches: int
    observed_nll_windows: int
    observed_target_count: int
    nonfinite_skips: int
    skip_reasons: dict[str, int]
    clipped_windows: int
    clip_rate: float | None
    grad_norm_mean: float | None
    grad_norm_min: float | None
    grad_norm_max: float | None
    grad_norm_first: float | None
    grad_norm_last: float | None
    first_attempt: int
    last_attempt: int
    first_update: int | None
    last_update: int | None


def _validate_window(w: WindowMetrics):
    if not isinstance(w, WindowMetrics):
        raise TypeError("expected CH20 WindowMetrics")
    _int(w.attempt, "attempt", minimum=1)
    _real(w.lr, "lr")
    _int(w.micro_batches, "micro_batches", minimum=1)
    _int(w.processed_micro_batches, "processed_micro_batches")
    _int(w.target_count, "target_count", minimum=w.micro_batches)
    _real(w.scale_before, "scale_before", positive=True)
    _real(w.scale_after, "scale_after", positive=True)
    if type(w.skipped) is not bool:
        raise ValueError("skipped must be bool")
    if w.processed_micro_batches > w.micro_batches:
        raise ValueError("processed_micro_batches exceeds micro_batches")
    complete = w.processed_micro_batches == w.micro_batches
    if not complete:
        if w.sum_nll is not None or w.mean_nll is not None or not w.skipped:
            raise ValueError("incomplete NLL requires a skipped window with no NLL summary")
    else:
        total = _real(w.sum_nll, "sum_nll")
        mean = _real(w.mean_nll, "mean_nll")
        if not math.isclose(total / w.target_count, mean, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("window mean NLL does not match target count")
    for name in ("grad_norm", "clipped_grad_norm"):
        value = getattr(w, name)
        if value is not None:
            _real(value, name)
    if w.clipped_grad_norm is not None:
        if w.grad_norm is None or (w.clipped_grad_norm > w.grad_norm and not math.isclose(
                w.clipped_grad_norm, w.grad_norm, rel_tol=1e-5, abs_tol=0)):
            raise ValueError("invalid post-clipping norm")
    if w.skipped:
        if w.update is not None or type(w.skip_reason) is not str or not w.skip_reason.strip():
            raise ValueError("a skipped window must have a reason and no update")
    else:
        _int(w.update, "update", minimum=1)
        if w.update > w.attempt or w.skip_reason is not None or not complete:
            raise ValueError("inconsistent successful window")
        if w.grad_norm is None or w.clipped_grad_norm is None:
            raise ValueError("successful window requires pre/post clipping norms")


def summarize_windows(windows: Iterable[WindowMetrics], *,
                      max_grad_norm: float | None = None) -> WindowSummary:
    """The loss, norms and clipping of the successful windows only; record the skips separately.

    clip_rate = the number of successful updates whose norm exceeded the clipping limit / the number
    of successful updates. nonfinite_skips tracks the reasons that explicitly mention non-finiteness
    or overflow, since all the CH20 skips are numeric failures but may have another cause.
    """
    limit = None if max_grad_norm is None else _real(
        max_grad_norm, "max_grad_norm", positive=True)
    records = tuple(windows)
    if not records or (isinstance(windows, Sized) and len(windows) != len(records)):
        raise ValueError("nonempty complete window sequence required")
    successes, sums, norms = [], [], []
    reasons = Counter()
    observed_count = observed_targets = skipped_targets = nonfinite = clipped = 0
    previous_attempt = previous_update = None
    for w in records:
        _validate_window(w)
        if previous_attempt is not None and w.attempt != previous_attempt + 1:
            raise ValueError("attempt indices must be contiguous")
        previous_attempt = w.attempt
        if w.sum_nll is not None:
            observed_count += 1
            observed_targets += w.target_count
        if w.skipped:
            skipped_targets += w.target_count
            reasons[w.skip_reason] += 1
            reason = w.skip_reason.lower()
            if any(fragment in reason for fragment in (
                    "nonfinite", "non-finite", "must be finite", "not finite", "nan", "overflow",
                    "infinite", "inf or", "or inf")):
                nonfinite += 1
            continue
        if previous_update is not None and w.update != previous_update + 1:
            raise ValueError("successful update indices must be contiguous")
        previous_update = w.update
        if limit is None:
            if not math.isclose(w.grad_norm, w.clipped_grad_norm, rel_tol=1e-5, abs_tol=0):
                raise ValueError("clipping observed without configured max_grad_norm")
        elif w.grad_norm > limit:
            clipped += 1
            if w.clipped_grad_norm > limit and not math.isclose(
                    w.clipped_grad_norm, limit, rel_tol=1e-5, abs_tol=0):
                raise ValueError("post-clipping norm exceeds declared limit")
        elif not math.isclose(w.grad_norm, w.clipped_grad_norm, rel_tol=1e-5, abs_tol=0):
            raise ValueError("unexpected clipping below declared limit")
        successes.append(w)
        sums.append(w.sum_nll)
        norms.append(w.grad_norm)
    updated = sum(w.target_count for w in successes)
    n_success = len(successes)
    total = math.fsum(sums)
    mean = total / updated if updated else None
    return WindowSummary(
        len(records), n_success, len(records) - n_success,
        updated + skipped_targets, updated, skipped_targets,
        total, mean, None if mean is None else _ppl(mean),
        sum(w.processed_micro_batches for w in records),
        sum(w.micro_batches for w in records),
        observed_count, observed_targets, nonfinite, dict(sorted(reasons.items())),
        clipped, clipped / n_success if n_success else None,
        math.fsum(norms) / n_success if n_success else None,
        min(norms) if n_success else None, max(norms) if n_success else None,
        norms[0] if n_success else None, norms[-1] if n_success else None,
        records[0].attempt, records[-1].attempt,
        successes[0].update if n_success else None,
        successes[-1].update if n_success else None,
    )


@dataclass(frozen=True)
class EpochObservation:
    epoch: int
    train: EvaluationMetrics
    val: EvaluationMetrics
    windows: WindowSummary | None = None

    def __post_init__(self):
        _int(self.epoch, "epoch")
        if not isinstance(self.train, EvaluationMetrics) or self.train.split != "train":
            raise ValueError("train must be a train evaluation")
        if not isinstance(self.val, EvaluationMetrics) or self.val.split != "val":
            raise ValueError("val must be a val evaluation")
        if self.windows is not None and not isinstance(self.windows, WindowSummary):
            raise TypeError("windows must be a WindowSummary or None")
        if self.epoch == 0 and self.windows is not None:
            raise ValueError("epoch zero is a baseline with no training windows")
        if self.windows is not None and self.windows.target_count != self.train.target_count:
            raise ValueError("training windows must cover the train split target count")


@dataclass(frozen=True)
class TrainingDiagnosis:
    best_epoch: int
    best_val_nll: float
    latest_epoch: int
    overfit_warning: bool
    warning_epochs: tuple[int, ...]
    min_delta: float
    patience: int


def diagnose_epochs(observations: Iterable[EpochObservation], *,
                    min_delta: float = 0.01, patience: int = 2) -> TrainingDiagnosis:
    """The lowest val NLL, descriptive only, with ties going to the earlier one.

    If train NLL fell from an earlier best-val point by > min_delta
    while val NLL rose from it by > min_delta for patience
    successive epochs, we issue a heuristic warning at the end of the run. We do not stop
    training; the pattern may come from noise, the small sample or a change in the distribution.
    """
    delta = _real(min_delta, "min_delta")
    _int(patience, "patience", minimum=1)
    rows = tuple(observations)
    if not rows or not all(isinstance(r, EpochObservation) for r in rows):
        raise ValueError("expected nonempty epoch observations")
    best = first = rows[0]
    previous = first.epoch - 1
    streak = []
    for item in rows:
        if item.epoch != previous + 1:
            raise ValueError("epoch observations must be contiguous and ordered")
        previous = item.epoch
        for name in ("train", "val"):
            baseline, current = getattr(first, name), getattr(item, name)
            if (baseline.fingerprint != current.fingerprint or
                    baseline.target_count != current.target_count):
                raise ValueError(f"{name} evaluation set changed between epochs")
        if item.val.mean_nll < best.val.mean_nll:
            best = item
            streak.clear()
        elif (item.val.mean_nll - best.val.mean_nll > delta and
              best.train.mean_nll - item.train.mean_nll > delta):
            streak.append(item.epoch)
        else:
            streak.clear()
    return TrainingDiagnosis(best.epoch, best.val.mean_nll, rows[-1].epoch,
                             len(streak) >= patience, tuple(streak), delta, patience)


def estimate_training_flops(parameter_count: int, updated_target_count: int) -> int:
    """6PD: a teaching approximation only, assuming three times the forward cost of the projections.

    D is the number of targets of the windows whose update was committed, not all the positions run. It ignores
    padding, skipped windows, evaluation, the cost of attention and the rest, and measures no time.
    """
    return 6 * _int(parameter_count, "parameter_count", minimum=1) * _int(
        updated_target_count, "updated_target_count")
