"""Running a model over a dataset and scoring every output."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from evalbench.bootstrap import DEFAULT_SEED, BootstrapResult, bootstrap_means
from evalbench.dataset import Example
from evalbench.metrics import Metric, score
from evalbench.models import Model

ProgressCallback = Callable[["ExampleResult"], None]


@dataclass(frozen=True, slots=True)
class ExampleResult:
    """The outcome of one example.

    ``scores`` is empty and ``error`` is set when generation or scoring raised.
    """

    id: str
    input: str
    expected: tuple[str, ...]
    output: str
    scores: dict[str, float]
    latency_seconds: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise the result to a JSON-compatible dict."""
        return {
            "id": self.id,
            "input": self.input,
            "expected": list(self.expected),
            "output": self.output,
            "scores": self.scores,
            "latency_seconds": round(self.latency_seconds, 4),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class RunResult:
    """All per-example results of one run plus aggregate scores."""

    model: str
    dataset: str
    metrics: tuple[str, ...]
    results: tuple[ExampleResult, ...]
    started_at: str
    duration_seconds: float
    concurrency: int
    aggregate: dict[str, float] = field(default_factory=dict)
    bootstrap: BootstrapResult | None = None

    @property
    def total(self) -> int:
        """Number of examples in the run."""
        return len(self.results)

    @property
    def errors(self) -> int:
        """Number of examples whose generation or scoring failed."""
        return sum(1 for result in self.results if result.error is not None)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the run to a JSON-compatible dict."""
        return {
            "model": self.model,
            "dataset": self.dataset,
            "metrics": list(self.metrics),
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 4),
            "concurrency": self.concurrency,
            "examples": self.total,
            "errors": self.errors,
            "aggregate": {name: round(value, 4) for name, value in self.aggregate.items()},
            "confidence_intervals": self.bootstrap.to_dict() if self.bootstrap else None,
            "results": [result.to_dict() for result in self.results],
        }


def evaluate_example(
    example: Example, model: Model, metrics: Mapping[str, Metric]
) -> ExampleResult:
    """Generate an output for one example and score it with every metric.

    Exceptions from the model or a metric are caught and recorded on the
    result, so one bad example cannot abort a run.
    """
    started = time.perf_counter()
    output = ""
    scores: dict[str, float] = {}
    error: str | None = None
    try:
        output = model.generate(example.input)
        scores = {
            name: score(metric, output, example.expected) for name, metric in metrics.items()
        }
    except Exception as exc:  # a failing example must not stop the whole run
        scores = {}
        error = f"{type(exc).__name__}: {exc}"
    return ExampleResult(
        id=example.id,
        input=example.input,
        expected=example.expected,
        output=output,
        scores=scores,
        latency_seconds=time.perf_counter() - started,
        error=error,
    )


def aggregate_scores(
    results: Sequence[ExampleResult], metric_names: Sequence[str]
) -> dict[str, float]:
    """Mean score per metric over all examples.

    An example that errored counts as 0.0 for every metric, so failures lower
    the aggregate instead of being silently left out.
    """
    if not results:
        return {name: 0.0 for name in metric_names}
    return {
        name: sum(result.scores.get(name, 0.0) for result in results) / len(results)
        for name in metric_names
    }


def bootstrap_scores(
    results: Sequence[ExampleResult], metric_names: Sequence[str], seed: int = DEFAULT_SEED
) -> BootstrapResult:
    """Confidence intervals for :func:`aggregate_scores`, counting errors as 0.0 too."""
    return bootstrap_means(
        {name: [result.scores.get(name, 0.0) for result in results] for name in metric_names},
        seed=seed,
    )


def run_eval(
    examples: Sequence[Example],
    model: Model,
    metrics: Mapping[str, Metric],
    *,
    concurrency: int = 4,
    dataset_name: str = "",
    on_result: ProgressCallback | None = None,
    seed: int = DEFAULT_SEED,
) -> RunResult:
    """Evaluate ``model`` on ``examples`` using a pool of ``concurrency`` threads.

    Results are returned in dataset order regardless of completion order.
    ``on_result`` is called once per example, in dataset order, from the
    calling thread. ``seed`` drives the bootstrap confidence intervals only; it
    is not passed to the model.

    Raises:
        ValueError: if ``concurrency`` is not positive.
    """
    if concurrency <= 0:
        raise ValueError("concurrency must be a positive integer")
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    results: list[ExampleResult] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for result in pool.map(lambda example: evaluate_example(example, model, metrics), examples):
            results.append(result)
            if on_result is not None:
                on_result(result)
    duration_seconds = time.perf_counter() - started
    metric_names = tuple(metrics)
    return RunResult(
        model=model.name,
        dataset=dataset_name,
        metrics=metric_names,
        results=tuple(results),
        started_at=started_at,
        duration_seconds=duration_seconds,
        concurrency=concurrency,
        aggregate=aggregate_scores(results, metric_names),
        bootstrap=bootstrap_scores(results, metric_names, seed),
    )
