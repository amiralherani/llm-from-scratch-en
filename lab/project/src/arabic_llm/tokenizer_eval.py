"""Text tokenization metrics and choosing the tokenizer on validation without using the test set."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol, TypedDict

from .tokenizer import ByteBPETokenizer


class TextRecord(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def language(self) -> str: ...


class Metrics(TypedDict):
    documents: int
    utf8_bytes: int
    codepoints: int
    content_tokens: int
    exact_roundtrips: int
    all_roundtrips_exact: bool | None
    bytes_per_token: float | None
    tokens_per_codepoint: float | None
    tokens_per_byte: float | None


class Evaluation(TypedDict):
    overall: Metrics
    by_language: dict[str, Metrics]


def _ratio(numerator: int, denominator: int) -> float | None:
    # an undefined ratio is not given an artificial zero value.
    return numerator / denominator if denominator else None


def _finish(documents: int, nbytes: int, nchars: int, ntokens: int, exact: int) -> Metrics:
    return {
        "documents": documents,
        "utf8_bytes": nbytes,
        "codepoints": nchars,
        "content_tokens": ntokens,
        "exact_roundtrips": exact,
        "all_roundtrips_exact": (exact == documents) if documents else None,
        "bytes_per_token": _ratio(nbytes, ntokens),
        "tokens_per_codepoint": _ratio(ntokens, nchars),
        "tokens_per_byte": _ratio(ntokens, nbytes),
    }


def measure(tokenizer: ByteBPETokenizer, texts: Iterable[str]) -> Metrics:
    """Compute the totals of the components, then their ratios, without BOS/EOS/PAD and without changing the texts."""
    if isinstance(texts, str):
        raise TypeError("texts must be an iterable of documents, not a string")
    documents = nbytes = nchars = ntokens = exact = 0
    for text in texts:
        ids = tokenizer.encode(text)
        if any(type(i) is not int or not 0 <= i < tokenizer.vocab_size
               or i in tokenizer.SPECIAL_IDS for i in ids):
            raise ValueError("encode produced an invalid content ID")
        decoded = tokenizer.decode(ids, skip_special_tokens=False, errors="strict")
        documents += 1
        nbytes += len(text.encode("utf-8", errors="strict"))
        nchars += len(text)  # Unicode code points, not visually perceived characters.
        ntokens += len(ids)
        exact += int(decoded == text)
    return _finish(documents, nbytes, nchars, ntokens, exact)


def evaluate_languages(
    tokenizer: ByteBPETokenizer,
    records: Iterable[TextRecord],
) -> Evaluation:
    """Sum by the language tag in the data, then sum the raw amounts overall."""
    groups: dict[str, list[str]] = {}
    for doc in records:
        if not isinstance(doc.language, str) or not doc.language:
            raise ValueError("document language must be a nonempty label")
        groups.setdefault(doc.language, []).append(doc.text)
    by_language = {
        name: measure(tokenizer, texts)
        for name, texts in sorted(groups.items())
    }
    return {
        "by_language": by_language,
        "overall": _finish(
            sum(row["documents"] for row in by_language.values()),
            sum(row["utf8_bytes"] for row in by_language.values()),
            sum(row["codepoints"] for row in by_language.values()),
            sum(row["content_tokens"] for row in by_language.values()),
            sum(row["exact_roundtrips"] for row in by_language.values()),
        ),
    }


def macro_tokens_per_byte(
    metrics: Evaluation,
    languages: Sequence[str] = ("ar", "en"),
) -> Fraction:
    """The validation function: the mean token density for each language, with equal weights and exact ratios."""
    if not languages or len(set(languages)) != len(languages):
        raise ValueError("languages must be nonempty and unique")
    overall = metrics["overall"]
    if overall["documents"] <= 0 or overall["exact_roundtrips"] != overall["documents"]:
        raise ValueError("perfect validation round-trip is required")
    ratios: list[Fraction] = []
    for lang in languages:
        if lang not in metrics["by_language"]:
            raise ValueError(f"missing validation language: {lang}")
        row = metrics["by_language"][lang]
        if row["utf8_bytes"] <= 0 or row["documents"] <= 0:
            raise ValueError(f"empty validation language: {lang}")
        if row["exact_roundtrips"] != row["documents"]:
            raise ValueError(f"round-trip failed for validation language: {lang}")
        ratios.append(Fraction(row["content_tokens"], row["utf8_bytes"]))
    return sum(ratios, start=Fraction(0)) / len(ratios)


@dataclass(frozen=True)
class ValidationCandidate:
    """The candidate carries no metrics from the test split."""
    cap: int
    actual_vocab_size: int
    metrics: Evaluation


def choose_validation_candidate(
    candidates: Sequence[ValidationCandidate],
    languages: Sequence[str] = ("ar", "en"),
) -> ValidationCandidate:
    """The lowest on the validation function first, then the smallest actual vocabulary, then the smallest ceiling."""
    if not candidates:
        raise ValueError("at least one validation candidate is required")
    if len({candidate.cap for candidate in candidates}) != len(candidates):
        raise ValueError("validation candidates must have unique caps")
    # check all the candidates before ordering.
    for candidate in candidates:
        if not ByteBPETokenizer.BASE_VOCAB_SIZE <= candidate.actual_vocab_size <= candidate.cap:
            raise ValueError("invalid candidate vocabulary size")
    return min(
        candidates,
        key=lambda c: (
            macro_tokens_per_byte(c.metrics, languages),
            c.actual_vocab_size,
            c.cap,
        ),
    )


def fraction_record(value: Fraction) -> Mapping[str, int | float]:
    """Saving the exact selection value and a decimal representation for the report."""
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal": float(value),
    }
