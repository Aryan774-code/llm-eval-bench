"""Scoring metrics, implemented without third-party libraries.

Every metric is a function ``(prediction, reference) -> float`` returning a
value in ``[0.0, 1.0]``. When an example lists several references,
:func:`score` takes the best one.

Text metrics compare *normalised* text: lowercased, punctuation removed, the
English articles "a", "an" and "the" removed, and whitespace collapsed. Two
exceptions keep wrong answers from comparing equal: the minus sign of a negative
number is kept, and a reference made up only of articles or punctuation (the
multiple-choice answer "A", the operator "%") is compared without removing them.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence

Metric = Callable[[str, str], float]

_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_WHITESPACE_RE = re.compile(r"\s+")
# A hyphen directly before a number, but not inside "2024-12" or "covid-19".
_NEGATIVE_RE = re.compile(r"(?<![\w)\]])-(?=\.?\d)")
# Not a punctuation character to Unicode, so it survives punctuation removal.
_MINUS_SIGN = "\u2212"


class MetricError(ValueError):
    """Raised for an unknown metric name or a reference a metric cannot use."""


def _fold(text: str) -> str:
    """Lowercase, compose accents (NFC) and mark the minus of negative numbers."""
    return _NEGATIVE_RE.sub(_MINUS_SIGN, unicodedata.normalize("NFC", text.lower()))


def _strip_punctuation(text: str) -> str:
    return "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and articles, and collapse whitespace.

    Composed and decomposed accents compare equal. The minus sign of a negative
    number is kept, as U+2212.
    """
    without_articles = _ARTICLES_RE.sub(" ", _strip_punctuation(_fold(text)))
    return _WHITESPACE_RE.sub(" ", without_articles).strip()


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


def _tokens_with_articles(text: str) -> list[str]:
    return _strip_punctuation(_fold(text)).split()


def _tokens_with_punctuation(text: str) -> list[str]:
    """Split into words, with every punctuation character as its own token."""
    return "".join(
        f" {char} " if unicodedata.category(char).startswith("P") else char for char in _fold(text)
    ).split()


def _token_pair(prediction: str, reference: str) -> tuple[list[str], list[str]]:
    """Tokenise both texts the same way, without erasing the whole reference.

    Full normalisation is used unless it leaves nothing of the reference. Then
    articles, and if need be punctuation, are kept on both sides. Otherwise the
    reference "A" would equal an empty prediction.
    """
    for tokenize in (_tokens, _tokens_with_articles, _tokens_with_punctuation):
        expected = tokenize(reference)
        if expected:
            return tokenize(prediction), expected
    return _tokens_with_punctuation(prediction), []


def exact_match(prediction: str, reference: str) -> float:
    """1.0 if the normalised prediction equals the normalised reference."""
    predicted, expected = _token_pair(prediction, reference)
    return 1.0 if predicted == expected else 0.0


def contains(prediction: str, reference: str) -> float:
    """1.0 if the normalised reference appears as a token run in the prediction.

    Matching is on whole tokens, so the reference "cat" is not found in
    "concatenate". An empty reference never matches.
    """
    haystack, needle = _token_pair(prediction, reference)
    if not needle:
        return 0.0
    width = len(needle)
    for start in range(len(haystack) - width + 1):
        if haystack[start : start + width] == needle:
            return 1.0
    return 0.0


def regex_match(prediction: str, reference: str) -> float:
    """1.0 if ``reference``, read as a regular expression, matches in the prediction.

    The search is case-insensitive and runs on the raw prediction, not the
    normalised one. Use ``^`` and ``$`` in the pattern to require a full match.

    Raises:
        MetricError: if ``reference`` is not a valid regular expression.
    """
    try:
        pattern = re.compile(reference, re.IGNORECASE | re.DOTALL)
    except re.error as exc:
        raise MetricError(f"invalid regular expression {reference!r}: {exc}") from exc
    return 1.0 if pattern.search(prediction) else 0.0


def _f_measure(overlap: int, prediction_length: int, reference_length: int) -> float:
    if prediction_length == 0 and reference_length == 0:
        return 1.0
    if overlap == 0:
        return 0.0
    precision = overlap / prediction_length
    recall = overlap / reference_length
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall, ignoring token order.

    Tokens are counted as a multiset, so a word repeated in the prediction only
    earns credit as many times as it appears in the reference.
    """
    predicted, expected = _token_pair(prediction, reference)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return _f_measure(overlap, len(predicted), len(expected))


def lcs_length(first: Sequence[str], second: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token sequences.

    Uses the standard dynamic programme with two rows, so memory is
    proportional to the shorter sequence.
    """
    if len(first) < len(second):
        first, second = second, first
    previous = [0] * (len(second) + 1)
    for item in first:
        current = [0]
        for column, other in enumerate(second, start=1):
            if item == other:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[column - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1: token overlap measured by the longest common subsequence.

    Unlike :func:`token_f1`, word order matters. Precision and recall are
    weighted equally (beta = 1).
    """
    predicted, expected = _token_pair(prediction, reference)
    return _f_measure(lcs_length(predicted, expected), len(predicted), len(expected))


METRICS: dict[str, Metric] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
    "rouge_l": rouge_l,
    "regex_match": regex_match,
    "contains": contains,
}


def resolve_metrics(names: Sequence[str]) -> dict[str, Metric]:
    """Look up metric functions by name, preserving order and dropping repeats.

    Raises:
        MetricError: if no names are given or a name is not registered.
    """
    resolved: dict[str, Metric] = {}
    for name in names:
        if name not in METRICS:
            known = ", ".join(sorted(METRICS))
            raise MetricError(f"unknown metric '{name}' (available: {known})")
        resolved[name] = METRICS[name]
    if not resolved:
        raise MetricError("at least one metric is required")
    return resolved


def score(metric: Metric, prediction: str, references: Sequence[str]) -> float:
    """Score ``prediction`` against each reference and return the best result."""
    return max(metric(prediction, reference) for reference in references)
