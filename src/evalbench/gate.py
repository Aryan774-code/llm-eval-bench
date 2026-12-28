"""Score thresholds for CI: ``--fail-under metric=value``."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

# Absorbs floating point error, so a mean of exactly 0.7 passes a 0.7 threshold.
TOLERANCE = 1e-9


class ThresholdError(ValueError):
    """Raised for a ``--fail-under`` value that cannot be applied to the run."""


def parse_thresholds(specs: Sequence[str], metric_names: Collection[str]) -> dict[str, float]:
    """Parse ``metric=value`` strings into a mapping of metric to minimum mean.

    Raises:
        ThresholdError: if a spec is malformed, the value is not between 0 and
            1, the metric is not one of ``metric_names``, or a metric is given
            twice.
    """
    thresholds: dict[str, float] = {}
    for spec in specs:
        name, separator, text = (part.strip() for part in spec.partition("="))
        if not separator or not name:
            raise ThresholdError(f"--fail-under must look like metric=value, got '{spec}'")
        if name not in metric_names:
            raise ThresholdError(
                f"--fail-under: metric '{name}' is not computed by this run "
                f"(--metrics is {','.join(metric_names)})"
            )
        if name in thresholds:
            raise ThresholdError(f"--fail-under: metric '{name}' is given more than once")
        try:
            value = float(text)
        except ValueError:
            value = -1.0
        if not 0 <= value <= 1:  # also false for nan
            raise ThresholdError(f"--fail-under: '{text}' is not a number between 0 and 1")
        thresholds[name] = value
    return thresholds


def missed_thresholds(
    aggregate: Mapping[str, float], thresholds: Mapping[str, float]
) -> list[str]:
    """Names of the metrics whose mean is below its threshold."""
    return [
        name for name, minimum in thresholds.items() if aggregate[name] < minimum - TOLERANCE
    ]
