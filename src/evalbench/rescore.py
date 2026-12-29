"""Scoring the outputs of an existing ``report.json`` again, without a model.

Useful after an upgrade that changes how text is normalised, or to add a metric
to a run that was expensive to produce.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evalbench.bootstrap import DEFAULT_SEED
from evalbench.compare import ReportError
from evalbench.metrics import Metric
from evalbench.runner import (
    ExampleResult,
    RunResult,
    finite_number,
    judge_details,
    rescore_result,
    summarise,
)


def read_report(path: Path) -> dict[str, Any]:
    """Read a ``report.json`` and check that it has the outline of a report.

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
    metrics = data.get("metrics")
    if not isinstance(metrics, list) or not all(isinstance(name, str) for name in metrics):
        raise ReportError(f"{path}: not an evalbench report ('metrics' must list metric names)")
    if not isinstance(data.get("results"), list):
        raise ReportError(f"{path}: not an evalbench report ('results' must be a list)")
    return data


def load_run(path: Path) -> tuple[dict[str, Any], tuple[ExampleResult, ...]]:
    """Read a report with its outputs. Returns the report's data and its results.

    Raises:
        ReportError: if the file is not a usable report or repeats an id.
    """
    data = read_report(path)
    results: list[ExampleResult] = []
    seen: set[str] = set()
    for index, record in enumerate(data["results"]):
        try:
            result = ExampleResult.from_dict(record)
        except ValueError as exc:
            raise ReportError(f"{path}: results[{index}]: {exc}") from exc
        if result.id in seen:
            raise ReportError(f"{path}: duplicate example id '{result.id}'")
        seen.add(result.id)
        results.append(result)
    if not results:
        raise ReportError(f"{path}: the report has no results to score")
    return data, tuple(results)


def _text(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def rescore_report(
    path: Path,
    metrics: Mapping[str, Metric],
    *,
    seed: int = DEFAULT_SEED,
    group_by: str | None = None,
) -> RunResult:
    """Score every stored output of the report at ``path`` with ``metrics``.

    No model is called. Examples whose generation failed stay errors. The new
    run keeps the model, dataset, start time and duration of the original and
    records the version that wrote it in ``rescored_from``.

    Raises:
        ReportError: if the report cannot be read.
    """
    data, results = load_run(path)
    concurrency = data.get("concurrency")
    return summarise(
        [rescore_result(result, metrics) for result in results],
        tuple(metrics),
        model=_text(data.get("model")),
        dataset=_text(data.get("dataset")),
        started_at=_text(data.get("started_at")),
        duration_seconds=finite_number(data.get("duration_seconds")) or 0.0,
        concurrency=concurrency if isinstance(concurrency, int) and concurrency > 0 else 1,
        seed=seed,
        group_by=group_by,
        rescored_from=_text(data.get("evalbench_version"), "before 0.2.0"),
        judge=judge_details(metrics),
    )
