"""Checking the ``llm_judge`` metric against answers a person has scored.

The package ships a small set of answers, each with the 1 to 5 score its author
gave it by the default rubric (``data/judge_calibration.jsonl``). Running the
judge over that set and comparing shows how far a given judge model can be
trusted before it is used on a real dataset.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from evalbench.dataset import DatasetError
from evalbench.judge import SCALE_MAX, SCALE_MIN, Judge, JudgeError
from evalbench.runner import SCHEMA_VERSION

BUNDLED_NAME = "judge_calibration.jsonl"


@dataclass(frozen=True, slots=True)
class CalibrationItem:
    """One hand-scored answer."""

    id: str
    input: str
    expected: tuple[str, ...]
    answer: str
    label: int
    note: str = ""


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    """An item with what the judge said about it. ``score`` is ``None`` after an error."""

    item: CalibrationItem
    score: int | None
    reasoning: str = ""
    cached: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "id": self.item.id,
            "label": self.item.label,
            "score": self.score,
            "difference": None if self.score is None else self.score - self.item.label,
            "reasoning": self.reasoning,
            "cached": self.cached,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Agreement between a judge and the labels of a calibration set."""

    dataset: str
    rows: tuple[CalibrationRow, ...]
    judge: dict[str, Any]

    @property
    def judged(self) -> tuple[CalibrationRow, ...]:
        """The rows that got a verdict."""
        return tuple(row for row in self.rows if row.score is not None)

    @property
    def errors(self) -> int:
        """Number of items the judge gave no verdict for."""
        return len(self.rows) - len(self.judged)

    def _share(self, tolerance: int) -> float | None:
        judged = self.judged
        if not judged:
            return None
        close = sum(1 for row in judged if abs((row.score or 0) - row.item.label) <= tolerance)
        return close / len(judged)

    @property
    def exact_agreement(self) -> float | None:
        """Share of judged items where the judge gave exactly the label."""
        return self._share(0)

    @property
    def within_one_agreement(self) -> float | None:
        """Share of judged items where the judge is at most one point from the label."""
        return self._share(1)

    @property
    def mean_absolute_error(self) -> float | None:
        """Mean distance between verdict and label, in points of the 1 to 5 scale."""
        judged = self.judged
        if not judged:
            return None
        return sum(abs((row.score or 0) - row.item.label) for row in judged) / len(judged)

    @property
    def weighted_kappa(self) -> float | None:
        """Cohen's kappa with quadratic weights: agreement beyond chance, 1 is perfect.

        ``None`` when nothing was judged or when chance agreement is already
        total (judge and labels each use a single value).
        """
        return quadratic_weighted_kappa(
            [(row.item.label, row.score) for row in self.judged if row.score is not None]
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict. See docs/integration.md."""

        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 4)

        return {
            "schema_version": SCHEMA_VERSION,
            "command": "calibrate",
            "dataset": self.dataset,
            "items": len(self.rows),
            "judged": len(self.judged),
            "errors": self.errors,
            "exact_agreement": rounded(self.exact_agreement),
            "within_one_agreement": rounded(self.within_one_agreement),
            "mean_absolute_error": rounded(self.mean_absolute_error),
            "weighted_kappa": rounded(self.weighted_kappa),
            "judge": self.judge,
            "results": [row.to_dict() for row in self.rows],
        }


def quadratic_weighted_kappa(pairs: Sequence[tuple[int, int]]) -> float | None:
    """Cohen's kappa with quadratic weights for ``(label, score)`` pairs on the 1 to 5 scale."""
    if not pairs:
        return None
    values = range(SCALE_MIN, SCALE_MAX + 1)
    total = len(pairs)
    labels = {value: sum(1 for label, _ in pairs if label == value) / total for value in values}
    scores = {value: sum(1 for _, score in pairs if score == value) / total for value in values}
    observed = sum((label - score) ** 2 for label, score in pairs) / total
    expected = sum(
        labels[first] * scores[second] * (first - second) ** 2
        for first in values
        for second in values
    )
    if expected == 0:
        return None
    return 1 - observed / expected


def _parse_item(record: Any, where: str) -> CalibrationItem:
    if not isinstance(record, dict):
        raise DatasetError(f"{where}: expected a JSON object")
    for key in ("input", "expected", "answer", "label"):
        if key not in record:
            raise DatasetError(f"{where}: missing required field '{key}'")
    expected = record["expected"]
    references = [expected] if isinstance(expected, str) else expected
    if (
        not isinstance(references, list)
        or not references
        or not all(isinstance(reference, str) for reference in references)
    ):
        raise DatasetError(f"{where}: 'expected' must be a string or a non-empty list of strings")
    if not isinstance(record["input"], str) or not isinstance(record["answer"], str):
        raise DatasetError(f"{where}: 'input' and 'answer' must be strings")
    label = record["label"]
    if isinstance(label, bool) or not isinstance(label, int) or not SCALE_MIN <= label <= SCALE_MAX:
        raise DatasetError(f"{where}: 'label' must be an integer from {SCALE_MIN} to {SCALE_MAX}")
    note = record.get("note", "")
    item_id = record.get("id")
    return CalibrationItem(
        id=where.rsplit(":", 1)[-1] if item_id is None else str(item_id),
        input=record["input"],
        expected=tuple(references),
        answer=record["answer"],
        label=label,
        note=note if isinstance(note, str) else "",
    )


def load_calibration(path: Path | None = None) -> tuple[str, tuple[CalibrationItem, ...]]:
    """Read a calibration set. Returns its name and its items.

    Without ``path`` the bundled set is read. A set is JSON Lines with
    ``input``, ``expected`` (a string or a list), ``answer`` and ``label`` (1
    to 5) on every line; ``id`` and ``note`` are optional.

    Raises:
        DatasetError: naming the file and the line of the first problem.
    """
    if path is None:
        name = f"bundled:{BUNDLED_NAME}"
        bundled = resources.files("evalbench") / "data" / BUNDLED_NAME
        text = bundled.read_text(encoding="utf-8")
    else:
        name = path.as_posix()
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise DatasetError(f"calibration set not found: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise DatasetError(f"cannot read calibration set: {path} ({exc})") from exc
    items: list[CalibrationItem] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{name}:{number}"
        try:
            record = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise DatasetError(f"{where}: invalid JSON") from exc
        item = _parse_item(record, where)
        if item.id in seen:
            raise DatasetError(f"{where}: duplicate id '{item.id}'")
        seen.add(item.id)
        items.append(item)
    if not items:
        raise DatasetError(f"{name}: the calibration set is empty")
    return name, tuple(items)


def calibrate(
    items: Sequence[CalibrationItem], judge: Judge, dataset: str = ""
) -> CalibrationResult:
    """Grade every item with ``judge`` and compare with its label.

    An item the judge gives no verdict for is kept as an error and left out of
    the agreement numbers.
    """
    rows: list[CalibrationRow] = []
    for item in items:
        try:
            verdict = judge.grade(item.input, item.answer, item.expected)
        except JudgeError as exc:
            rows.append(CalibrationRow(item, None, error=f"{type(exc).__name__}: {exc}"))
        else:
            rows.append(CalibrationRow(item, verdict.score, verdict.reasoning, verdict.cached))
    return CalibrationResult(dataset=dataset, rows=tuple(rows), judge=judge.describe())


def render_calibration(result: CalibrationResult) -> str:
    """The agreement numbers and the items the judge scored differently, as plain text."""

    def share(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        f"Judge:    {result.judge['model']}",
        f"Set:      {result.dataset}",
        f"Items:    {len(result.rows)} ({result.errors} errors)",
        "",
        f"Exact agreement:        {share(result.exact_agreement)}",
        f"Within one point:       {share(result.within_one_agreement)}",
        f"Mean absolute error:    {number(result.mean_absolute_error)}",
        f"Weighted kappa:         {number(result.weighted_kappa)}",
    ]
    different = [row for row in result.judged if row.score != row.item.label]
    if different:
        lines += ["", "Scored differently from the label:"]
        lines += [
            f"  {row.item.id}: label {row.item.label}, judge {row.score}"
            + (f" ({' '.join(row.reasoning.split())})" if row.reasoning else "")
            for row in different
        ]
    failed = [row for row in result.rows if row.error is not None]
    if failed:
        lines += ["", "No verdict:"]
        lines += [f"  {row.item.id}: {row.error}" for row in failed]
    return "\n".join(lines)
