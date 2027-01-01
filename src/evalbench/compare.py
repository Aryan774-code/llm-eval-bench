"""Comparing two ``report.json`` files, example by example.

Examples are matched by id. Two scores are only compared when they measure the
same thing: the metric is in both reports, and the example has the same input
and references in both. Everything else is listed separately and never folded
into a delta.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalbench.report import table_cell
from evalbench.runner import SCHEMA_VERSION, finite_number

# Smaller score differences than this are floating point noise.
TOLERANCE = 1e-9


class ReportError(ValueError):
    """Raised when a file is not a readable evalbench JSON report."""


@dataclass(frozen=True, slots=True)
class ReportRow:
    """One example from a report. With an ``error``, scores can be missing from ``scores``."""

    id: str
    input: str
    expected: tuple[str, ...]
    scores: dict[str, float]
    error: str | None


@dataclass(frozen=True, slots=True)
class LoadedReport:
    """The parts of a ``report.json`` that a comparison needs."""

    model: str
    dataset: str
    metrics: tuple[str, ...]
    rows: dict[str, ReportRow]
    #: The evalbench version that wrote the report; ``None`` before 0.2.0.
    version: str | None = None

    @property
    def errors(self) -> int:
        """Number of examples that errored."""
        return sum(1 for row in self.rows.values() if row.error is not None)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report's header to a JSON-compatible dict."""
        return {
            "evalbench_version": self.version,
            "model": self.model,
            "dataset": self.dataset,
            "metrics": list(self.metrics),
            "examples": len(self.rows),
            "errors": self.errors,
        }


@dataclass(frozen=True, slots=True)
class ScorePair:
    """An old and a new value of one metric. ``None`` means there is no value."""

    old: float | None
    new: float | None

    @property
    def delta(self) -> float | None:
        """New minus old, or ``None`` if either side is missing."""
        if self.old is None or self.new is None:
            return None
        difference = self.new - self.old
        return 0.0 if abs(difference) <= TOLERANCE else difference

    def to_dict(self, *, with_delta: bool = True) -> dict[str, float | None]:
        """Serialise to a JSON-compatible dict."""
        data = {"old": _rounded(self.old), "new": _rounded(self.new)}
        if with_delta:
            data["delta"] = _rounded(self.delta)
        return data


@dataclass(frozen=True, slots=True)
class ExampleChange:
    """The metrics whose score changed for one example."""

    id: str
    scores: dict[str, ScorePair]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "id": self.id,
            "scores": {name: pair.to_dict() for name, pair in self.scores.items()},
        }


@dataclass(frozen=True, slots=True)
class ExampleNote:
    """An example listed without a score change, and its error if it has one."""

    id: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {"id": self.id, "error": self.error}


@dataclass(frozen=True, slots=True)
class Comparison:
    """The differences between two reports.

    ``aggregate`` holds means over the examples that are the same in both
    reports; ``whole_reports`` holds each report's mean over all its own
    examples. A score that is missing because of an error counts as 0 in both, as
    it does in a run.
    """

    old: LoadedReport
    new: LoadedReport
    metrics: tuple[str, ...]
    compared: int
    aggregate: dict[str, ScorePair]
    whole_reports: dict[str, ScorePair]
    improved: tuple[ExampleChange, ...]
    regressed: tuple[ExampleChange, ...]
    mixed: tuple[ExampleChange, ...]
    unchanged: int
    errors_appeared: tuple[ExampleNote, ...]
    errors_disappeared: tuple[ExampleNote, ...]
    errors_in_both: tuple[ExampleNote, ...]
    added: tuple[ExampleNote, ...]
    removed: tuple[ExampleNote, ...]
    redefined: tuple[ExampleNote, ...]

    @property
    def same_examples(self) -> bool:
        """True if both reports cover exactly the same examples."""
        return not (self.added or self.removed or self.redefined)

    @property
    def metrics_only_in_old(self) -> tuple[str, ...]:
        """Metrics that the new report does not have."""
        return tuple(name for name in self.old.metrics if name not in self.new.metrics)

    @property
    def metrics_only_in_new(self) -> tuple[str, ...]:
        """Metrics that the old report does not have."""
        return tuple(name for name in self.new.metrics if name not in self.old.metrics)

    def warnings(self) -> list[str]:
        """Plain sentences about what could not be compared."""
        notes: list[str] = []
        if self.old.version != self.new.version:
            notes.append(
                f"The reports were written by different evalbench versions "
                f"({_version_label(self.old.version)} and {_version_label(self.new.version)}). "
                "Text normalisation can differ between versions, so a score change may not "
                "be a model change. Run 'evalbench rescore' on the older report to score "
                "both the same way."
            )
        if "llm_judge" in self.metrics:
            notes.append(
                "llm_judge scores are given by a model and are not repeatable. A difference "
                "in them can come from the judge and not from the outputs."
            )
        if not self.metrics:
            notes.append("The reports have no metric in common, so no scores were compared.")
        for side, names in (("old", self.metrics_only_in_old), ("new", self.metrics_only_in_new)):
            if names:
                notes.append(f"Only in the {side} report, not compared: {', '.join(names)}.")
        if not self.compared:
            notes.append("The reports have no example in common, so there are no deltas.")
        elif not self.same_examples:
            notes.append(
                "The example sets differ. Deltas cover only the examples with the same id, "
                "input and references in both reports."
            )
        return notes

    def to_dict(self) -> dict[str, Any]:
        """Serialise the comparison to a JSON-compatible dict."""
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "command": "compare",
            "old": self.old.to_dict(),
            "new": self.new.to_dict(),
            "warnings": self.warnings(),
            "compared_examples": self.compared,
            "aggregate": {name: pair.to_dict() for name, pair in self.aggregate.items()},
            "whole_reports": {
                name: pair.to_dict(with_delta=False) for name, pair in self.whole_reports.items()
            },
            "unchanged": self.unchanged,
        }
        for key in (
            "improved", "regressed", "mixed", "errors_appeared", "errors_disappeared",
            "errors_in_both", "added", "removed", "redefined",
        ):
            data[key] = [item.to_dict() for item in getattr(self, key)]
        return data


def _version_label(version: str | None) -> str:
    return "before 0.2.0" if version is None else version


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _parse_row(record: Any, metrics: Sequence[str], where: str) -> ReportRow:
    try:
        row = ReportRow(
            id=record["id"],
            input=record["input"],
            expected=tuple(record["expected"]),
            scores=dict(record["scores"]),
            error=record["error"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReportError(f"{where}: malformed result ({type(exc).__name__}: {exc})") from exc
    if not isinstance(row.id, str) or not isinstance(row.input, str):
        raise ReportError(f"{where}: 'id' and 'input' must be strings")
    if row.error is not None:
        if not isinstance(row.error, str):
            raise ReportError(f"{where}: 'error' must be a string or null")
        metrics = [name for name in metrics if name in row.scores]  # those that did not fail
    for name in metrics:
        value = finite_number(row.scores.get(name))
        if value is None:
            raise ReportError(
                f"{where}: no usable '{name}' score for example '{row.id}' "
                "(a score must be a finite number)"
            )
        row.scores[name] = value
    return row


def load_report(path: Path) -> LoadedReport:
    """Read a ``report.json`` written by any version of evalbench.

    Raises:
        ReportError: if the file cannot be read or is not an evalbench report.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ReportError(f"report not found: {path}") from exc
    except OSError as exc:
        raise ReportError(f"cannot read report: {path} ({exc.strerror})") from exc
    except RecursionError as exc:
        raise ReportError(f"{path}: not valid JSON (nested too deeply)") from exc
    except ValueError as exc:  # invalid JSON or invalid UTF-8
        raise ReportError(f"{path}: not valid JSON ({exc})") from exc

    if not isinstance(data, dict):
        raise ReportError(f"{path}: not an evalbench report (expected a JSON object)")
    metrics, results = data.get("metrics"), data.get("results")
    if not isinstance(metrics, list) or not all(isinstance(name, str) for name in metrics):
        raise ReportError(f"{path}: not an evalbench report ('metrics' must list metric names)")
    if not isinstance(results, list):
        raise ReportError(f"{path}: not an evalbench report ('results' must be a list)")

    version = data.get("evalbench_version")
    rows: dict[str, ReportRow] = {}
    for index, record in enumerate(results):
        row = _parse_row(record, metrics, f"{path}: results[{index}]")
        if row.id in rows:
            raise ReportError(f"{path}: duplicate example id '{row.id}', cannot match by id")
        rows[row.id] = row
    return LoadedReport(
        model=str(data.get("model", "")),
        dataset=str(data.get("dataset", "")),
        metrics=tuple(metrics),
        rows=rows,
        version=version if isinstance(version, str) else None,
    )


def _mean(rows: Sequence[ReportRow], metric: str) -> float | None:
    if not rows:
        return None
    return math.fsum(row.scores.get(metric, 0.0) for row in rows) / len(rows)


def compare_reports(old: LoadedReport, new: LoadedReport) -> Comparison:
    """Work out what changed between two reports.

    An example whose score rose on at least one shared metric and fell on none
    is improved, the reverse is regressed, and one with both is mixed. Examples
    that errored on either side are reported as errors, not as score changes.
    """
    metrics = tuple(name for name in old.metrics if name in new.metrics)
    improved: list[ExampleChange] = []
    regressed: list[ExampleChange] = []
    mixed: list[ExampleChange] = []
    appeared: list[ExampleNote] = []
    disappeared: list[ExampleNote] = []
    in_both: list[ExampleNote] = []
    redefined: list[ExampleNote] = []
    pairs: list[tuple[ReportRow, ReportRow]] = []
    unchanged = 0

    for before in old.rows.values():
        after = new.rows.get(before.id)
        if after is None:
            continue
        if (before.input, before.expected) != (after.input, after.expected):
            redefined.append(ExampleNote(after.id, after.error))
            continue
        pairs.append((before, after))
        if before.error is not None and after.error is not None:
            in_both.append(ExampleNote(after.id, after.error))
        elif after.error is not None:
            appeared.append(ExampleNote(after.id, after.error))
        elif before.error is not None:
            disappeared.append(ExampleNote(before.id, before.error))
        elif metrics:
            scores = {name: ScorePair(before.scores[name], after.scores[name]) for name in metrics}
            changed = {name: pair for name, pair in scores.items() if pair.delta}
            rose = any((pair.delta or 0) > 0 for pair in changed.values())
            fell = any((pair.delta or 0) < 0 for pair in changed.values())
            if not changed:
                unchanged += 1
            elif rose and fell:
                mixed.append(ExampleChange(before.id, changed))
            else:
                (improved if rose else regressed).append(ExampleChange(before.id, changed))

    old_rows, new_rows = list(old.rows.values()), list(new.rows.values())
    return Comparison(
        old=old,
        new=new,
        metrics=metrics,
        compared=len(pairs),
        aggregate={
            name: ScorePair(
                _mean([before for before, _ in pairs], name),
                _mean([after for _, after in pairs], name),
            )
            for name in metrics
        },
        whole_reports={
            name: ScorePair(_mean(old_rows, name), _mean(new_rows, name)) for name in metrics
        },
        improved=tuple(improved),
        regressed=tuple(regressed),
        mixed=tuple(mixed),
        unchanged=unchanged,
        errors_appeared=tuple(appeared),
        errors_disappeared=tuple(disappeared),
        errors_in_both=tuple(in_both),
        added=tuple(ExampleNote(row.id, row.error) for row in new_rows if row.id not in old.rows),
        removed=tuple(ExampleNote(row.id, row.error) for row in old_rows if row.id not in new.rows),
        redefined=tuple(redefined),
    )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], numeric: int = 0) -> list[str]:
    """A Markdown table padded to line up in a terminal.

    The last ``numeric`` columns are right-aligned.
    """
    widths = [max(3, *(len(row[column]) for row in (header, *rows))) for column in range(len(header))]
    first_numeric = len(header) - numeric

    def line(cells: Sequence[str]) -> str:
        padded = [
            cell.ljust(width) if column < first_numeric else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(cells, widths))
        ]
        return f"| {' | '.join(padded)} |"

    rule = [
        "-" * width if column < first_numeric else "-" * (width - 1) + ":"
        for column, width in enumerate(widths)
    ]
    return [line(header), line(rule), *(line(row) for row in rows)]


def _number(value: float | None, sign: str = "") -> str:
    return "n/a" if value is None else f"{value:{sign}.3f}"


def _change_rows(changes: Sequence[ExampleChange]) -> list[list[str]]:
    return [
        [
            table_cell(change.id, limit=None),
            table_cell(name),
            _number(pair.old),
            _number(pair.new),
            _number(pair.delta, "+"),
        ]
        for change in changes
        for name, pair in change.scores.items()
    ]


def render_comparison(comparison: Comparison) -> str:
    """Render a comparison as Markdown that also reads well as plain text."""
    old, new = comparison.old, comparison.new
    lines = ["# Report comparison", ""]
    lines += _table(
        ["", "Old", "New"],
        [
            ["evalbench", _version_label(old.version), _version_label(new.version)],
            ["Model", table_cell(old.model), table_cell(new.model)],
            ["Dataset", table_cell(old.dataset), table_cell(new.dataset)],
            ["Examples", str(len(old.rows)), str(len(new.rows))],
            ["Errors", str(old.errors), str(new.errors)],
        ],
    )
    for warning in comparison.warnings():
        lines += ["", f"Note: {warning}"]

    if comparison.metrics and comparison.compared:
        lines += [
            "",
            "## Aggregate scores",
            "",
            f"Mean over the examples compared ({comparison.compared}). A score missing "
            + "because of an error counts as 0.",
            "",
        ]
        lines += _table(
            ["Metric", "Old", "New", "Delta"],
            [
                [table_cell(name), _number(pair.old), _number(pair.new), _number(pair.delta, "+")]
                for name, pair in comparison.aggregate.items()
            ],
            numeric=3,
        )
    if comparison.metrics and not comparison.same_examples:
        lines += [
            "",
            "Each report over its own examples. These differ, so no delta is given.",
            "",
        ]
        lines += _table(
            ["Metric", "Old", "New"],
            [
                [table_cell(name), _number(pair.old), _number(pair.new)]
                for name, pair in comparison.whole_reports.items()
            ],
            numeric=2,
        )

    lines += ["", "## Examples", ""]
    change_sections = (
        ("Regressed", comparison.regressed),
        ("Improved", comparison.improved),
        ("Mixed (better on one metric, worse on another)", comparison.mixed),
    )
    note_sections = (
        ("Errors that appeared", comparison.errors_appeared),
        ("Errors that disappeared", comparison.errors_disappeared),
        ("Errors in both", comparison.errors_in_both),
        ("Added", comparison.added),
        ("Removed", comparison.removed),
        ("Same id, different input or references", comparison.redefined),
    )
    counts = [(title, len(items)) for title, items in (*change_sections, *note_sections)]
    counts.insert(3, ("Unchanged", comparison.unchanged))
    lines += [f"- {title}: {count}" for title, count in counts]

    for title, changes in change_sections:
        if changes:
            lines += ["", f"### {title}", ""]
            header = ["ID", "Metric", "Old", "New", "Delta"]
            lines += _table(header, _change_rows(changes), numeric=3)
    for title, notes in note_sections:
        if notes:
            lines += ["", f"### {title}", ""]
            lines += _table(
                ["ID", "Error"],
                [[table_cell(note.id, limit=None), table_cell(note.error or "")] for note in notes],
            )
    return "\n".join(lines)
