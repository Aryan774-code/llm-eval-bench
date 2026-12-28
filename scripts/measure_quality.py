"""Score the hand-checked reference cases in ``tests/reference_cases.py``.

Run it from the repository root::

    python scripts/measure_quality.py

It prints how many ``token_f1`` and ``rouge_l`` cases give exactly the value
worked out by hand, and how often ``exact_match`` agrees with a human
judgement on the normalisation pairs. The exit code is 1 if a metric case is
wrong or a normalisation pair disagrees without being listed as known.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from reference_cases import (  # noqa: E402 - needs the path set above
    KNOWN_DISAGREEMENTS,
    NORMALISATION_PAIRS,
    ROUGE_L_CASES,
    TOKEN_F1_CASES,
)

from evalbench.metrics import Metric, exact_match, rouge_l, token_f1  # noqa: E402

#: Largest difference from the hand-worked fraction that counts as the same value.
TOLERANCE = 1e-12


def wrong_cases(metric: Metric, cases: list[tuple[str, str, Fraction]]) -> list[str]:
    """Descriptions of the cases where ``metric`` differs from the hand-worked value."""
    return [
        f"{prediction!r} against {reference!r}: got {metric(prediction, reference):.6f}, "
        f"worked out {expected} = {float(expected):.6f}"
        for prediction, reference, expected in cases
        if abs(metric(prediction, reference) - float(expected)) > TOLERANCE
    ]


def disagreements() -> list[tuple[str, str, bool]]:
    """The normalisation pairs where ``exact_match`` differs from the human judgement."""
    return [
        (prediction, reference, should_match)
        for prediction, reference, should_match in NORMALISATION_PAIRS
        if (exact_match(prediction, reference) == 1.0) != should_match
    ]


def summary() -> dict[str, tuple[int, int]]:
    """``(agreeing, total)`` for each of the three sets."""
    f1_wrong = wrong_cases(token_f1, TOKEN_F1_CASES)
    rouge_wrong = wrong_cases(rouge_l, ROUGE_L_CASES)
    return {
        "token_f1": (len(TOKEN_F1_CASES) - len(f1_wrong), len(TOKEN_F1_CASES)),
        "rouge_l": (len(ROUGE_L_CASES) - len(rouge_wrong), len(ROUGE_L_CASES)),
        "normalisation": (
            len(NORMALISATION_PAIRS) - len(disagreements()),
            len(NORMALISATION_PAIRS),
        ),
    }


def main() -> int:
    """Print the agreement and return the exit code."""
    failed = False
    for name, metric, cases in (
        ("token_f1", token_f1, TOKEN_F1_CASES),
        ("rouge_l", rouge_l, ROUGE_L_CASES),
    ):
        wrong = wrong_cases(metric, cases)
        print(f"{name}: {len(cases) - len(wrong)} of {len(cases)} hand-worked cases agree")
        for line in wrong:
            print(f"  WRONG {line}")
        failed = failed or bool(wrong)

    differing = disagreements()
    total = len(NORMALISATION_PAIRS)
    should = sum(1 for _, _, should_match in NORMALISATION_PAIRS if should_match)
    print(
        f"normalisation (exact_match): {total - len(differing)} of {total} pairs agree with "
        f"the human judgement ({should} should match, {total - should} should not)"
    )
    for prediction, reference, should_match in differing:
        wanted = "should match" if should_match else "should not match"
        reason = KNOWN_DISAGREEMENTS.get((prediction, reference))
        if reason is None:
            failed = True
        note = f"known limit: {reason}" if reason else "NOT EXPECTED"
        print(f"  differs: {prediction!r} against {reference!r} {wanted} ({note})")
    for pair in KNOWN_DISAGREEMENTS:
        if pair not in {(prediction, reference) for prediction, reference, _ in differing}:
            failed = True
            print(f"  listed as a known limit but agrees: {pair[0]!r} against {pair[1]!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")  # type: ignore[union-attr]
    raise SystemExit(main())
