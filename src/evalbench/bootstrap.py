"""Bootstrap confidence intervals for mean scores.

The percentile bootstrap: draw the examples again with replacement many times,
take the mean each time, and report the range holding the middle 95% of those
means. The draws come from a seeded generator, so the same scores and seed
always give the same interval.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_CONFIDENCE = 0.95
DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 0


@dataclass(frozen=True, slots=True)
class Interval:
    """Lower and upper bound of a confidence interval."""

    low: float
    high: float

    def __str__(self) -> str:
        return f"[{self.low:.3f}, {self.high:.3f}]"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """One interval per metric, with the settings that produced them.

    An interval is ``None`` when there are fewer than two examples: resampling
    a single score can only return that score, and a zero-width interval would
    claim certainty that is not there.
    """

    intervals: dict[str, Interval | None]
    confidence: float = DEFAULT_CONFIDENCE
    resamples: int = DEFAULT_RESAMPLES
    seed: int = DEFAULT_SEED

    def to_dict(self) -> dict[str, Any]:
        """Serialise the intervals and settings to a JSON-compatible dict."""
        return {
            "method": "percentile bootstrap",
            "confidence": self.confidence,
            "resamples": self.resamples,
            "seed": self.seed,
            "intervals": {
                name: None
                if interval is None
                else {"low": round(interval.low, 4), "high": round(interval.high, 4)}
                for name, interval in self.intervals.items()
            },
        }


def bootstrap_means(
    scores: Mapping[str, Sequence[float]],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> BootstrapResult:
    """Estimate a confidence interval for the mean of each metric's scores.

    ``scores`` maps a metric name to one score per example. Every metric is
    resampled with the same draws, so adding a metric does not change the
    intervals of the others.

    Raises:
        ValueError: if ``confidence`` is not between 0 and 1, ``resamples`` is
            not positive, or the metrics have different numbers of scores.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if resamples <= 0:
        raise ValueError("resamples must be a positive integer")
    sizes = {len(values) for values in scores.values()}
    if len(sizes) > 1:
        raise ValueError("every metric needs the same number of scores")
    size = sizes.pop() if sizes else 0
    if size < 2:
        return BootstrapResult({name: None for name in scores}, confidence, resamples, seed)

    draw = random.Random(seed).random
    means: dict[str, list[float]] = {name: [] for name in scores}
    for _ in range(resamples):
        # int(random() * n) rather than choices(): only random() is documented
        # to give the same sequence for a seed in every Python version.
        picks = [int(draw() * size) for _ in range(size)]
        for name, values in scores.items():
            means[name].append(math.fsum([values[pick] for pick in picks]) / size)

    tail = int((1 - confidence) / 2 * resamples)
    intervals: dict[str, Interval | None] = {}
    for name, values in means.items():
        values.sort()
        intervals[name] = Interval(low=values[tail], high=values[-1 - tail])
    return BootstrapResult(intervals, confidence, resamples, seed)
