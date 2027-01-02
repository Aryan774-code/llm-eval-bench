"""Running a model over a dataset and scoring every output."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from evalbench import __version__
from evalbench.bootstrap import DEFAULT_SEED, BootstrapResult, bootstrap_means
from evalbench.dataset import DatasetError, Example
from evalbench.judge import Judge
from evalbench.metrics import Metric, MetricError, score, validate_reference
from evalbench.models import Generation, Model, ModelError

ProgressCallback = Callable[["ExampleResult"], None]

#: Version of the JSON shapes this package writes. See docs/integration.md.
SCHEMA_VERSION = 1
#: Group name for examples that do not have the ``--group-by`` key.
MISSING_GROUP = "(missing)"


@dataclass(frozen=True, slots=True)
class ExampleResult:
    """The outcome of one example.

    ``scores`` is empty and ``error`` is set when generation or scoring raised.
    ``truncated`` is true when the model's reply was cut off (see
    :class:`evalbench.models.Generation`); the scores are then for a partial
    output. Token counts are ``None`` for models that do not report them.
    """

    id: str
    input: str
    expected: tuple[str, ...]
    output: str
    scores: dict[str, float]
    latency_seconds: float
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    #: The verdict of the ``llm_judge`` metric: its 1 to 5 score, its reasoning
    #: and whether it came from the cache. ``None`` when that metric did not run.
    judge: dict[str, Any] | None = None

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
            "truncated": self.truncated,
            "stop_reason": self.stop_reason,
            "usage": (
                None
                if self.input_tokens is None and self.output_tokens is None
                else {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}
            ),
            "metadata": self.metadata,
            "judge": self.judge,
        }

    @classmethod
    def from_dict(cls, record: Any) -> ExampleResult:
        """Rebuild a result from :meth:`to_dict` output, as found in a report.

        Keys added after version 0.1.0 are optional, so old reports load.

        Raises:
            ValueError: if ``record`` is not a usable result.
        """
        if not isinstance(record, dict):
            raise ValueError("a result must be a JSON object")
        for key in ("id", "input", "expected"):
            if key not in record:
                raise ValueError(f"missing '{key}'")
        if not isinstance(record["id"], str) or not isinstance(record["input"], str):
            raise ValueError("'id' and 'input' must be strings")
        expected = record["expected"]
        if (
            not isinstance(expected, list)
            or not expected
            or not all(isinstance(item, str) for item in expected)
        ):
            raise ValueError("'expected' must be a non-empty list of strings")
        output = record.get("output", "")
        error = record.get("error")
        if not isinstance(output, str):
            raise ValueError("'output' must be a string")
        if error is not None and not isinstance(error, str):
            raise ValueError("'error' must be a string or null")
        scores = record.get("scores") or {}
        if not isinstance(scores, dict):
            raise ValueError("'scores' must be an object")
        clean_scores: dict[str, float] = {}
        for name, value in scores.items():
            number = finite_number(value)
            if number is None:
                raise ValueError(f"score '{name}' is not a finite number")
            clean_scores[str(name)] = number
        usage = record.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        metadata = record.get("metadata")
        stop_reason = record.get("stop_reason")
        judge = record.get("judge")
        return cls(
            id=record["id"],
            input=record["input"],
            expected=tuple(expected),
            output=output,
            scores=clean_scores,
            latency_seconds=finite_number(record.get("latency_seconds")) or 0.0,
            error=error,
            metadata=dict(metadata) if isinstance(metadata, dict) else {},
            truncated=record.get("truncated") is True,
            stop_reason=stop_reason if isinstance(stop_reason, str) else None,
            input_tokens=_token_count(usage.get("input_tokens")),
            output_tokens=_token_count(usage.get("output_tokens")),
            judge=dict(judge) if isinstance(judge, dict) else None,
        )


def finite_number(value: Any) -> float | None:
    """``value`` as a float, or ``None`` if it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # an integer such as 10**400
        return None
    return number if math.isfinite(number) else None


def _token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


@dataclass(frozen=True, slots=True)
class GroupSummary:
    """Mean scores of the examples that share one ``--group-by`` value."""

    examples: int
    errors: int
    aggregate: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "examples": self.examples,
            "errors": self.errors,
            "aggregate": {name: round(value, 4) for name, value in self.aggregate.items()},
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
    evalbench_version: str = __version__
    group_by: str | None = None
    groups: dict[str, GroupSummary] = field(default_factory=dict)
    #: Number of results taken from an earlier, interrupted run (``--resume``).
    resumed: int = 0
    #: Version that wrote the report this run was rescored from, if it was.
    rescored_from: str | None = None
    #: Settings and counters of the ``llm_judge`` metric, if it ran.
    judge: dict[str, Any] | None = None

    @property
    def total(self) -> int:
        """Number of examples in the run."""
        return len(self.results)

    @property
    def errors(self) -> int:
        """Number of examples whose generation or scoring failed."""
        return sum(1 for result in self.results if result.error is not None)

    @property
    def truncated(self) -> int:
        """Number of examples whose output was cut off by the model's token limit."""
        return sum(1 for result in self.results if result.truncated)

    @property
    def usage(self) -> dict[str, int] | None:
        """Token usage summed over the examples, or ``None`` if none was reported."""
        counted = [
            result
            for result in self.results
            if result.input_tokens is not None or result.output_tokens is not None
        ]
        if not counted:
            return None
        return {
            "requests": len(counted),
            "input_tokens": sum(result.input_tokens or 0 for result in counted),
            "output_tokens": sum(result.output_tokens or 0 for result in counted),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialise the run to a JSON-compatible dict."""
        return {
            "schema_version": SCHEMA_VERSION,
            "evalbench_version": self.evalbench_version,
            "model": self.model,
            "dataset": self.dataset,
            "metrics": list(self.metrics),
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 4),
            "concurrency": self.concurrency,
            "examples": self.total,
            "errors": self.errors,
            "truncated": self.truncated,
            "resumed": self.resumed,
            "rescored_from": self.rescored_from,
            "usage": self.usage,
            "aggregate": {name: round(value, 4) for name, value in self.aggregate.items()},
            "confidence_intervals": self.bootstrap.to_dict() if self.bootstrap else None,
            "group_by": self.group_by,
            "groups": {name: group.to_dict() for name, group in self.groups.items()},
            "judge": self.judge,
            "results": [result.to_dict() for result in self.results],
        }


def validate_examples(
    examples: Sequence[Example], metric_names: Sequence[str], source: str = "dataset"
) -> None:
    """Check every reference against every metric before any model call.

    A ``regex_match`` reference that does not compile, or that the guard in
    :func:`evalbench.metrics.compile_pattern` refuses, would otherwise only
    show up as an errored example in the middle of a paid run.

    Raises:
        DatasetError: naming ``source`` and the line of the first bad reference.
    """
    for example in examples:
        for name in metric_names:
            for reference in example.expected:
                try:
                    validate_reference(name, reference)
                except MetricError as exc:
                    line = "" if example.line_number is None else f":{example.line_number}"
                    raise DatasetError(
                        f"{source}{line}: example '{example.id}': {name}: {exc}"
                    ) from exc


def score_example(
    question: str, output: str, expected: Sequence[str], metrics: Mapping[str, Metric]
) -> tuple[dict[str, float], str | None, dict[str, Any] | None]:
    """Score one output with every metric. Returns ``(scores, error, verdict)``.

    A :class:`evalbench.judge.Judge` among the metrics is asked once per
    example, with the question and all references; its verdict is the third
    item, otherwise ``None``. A metric that raises has no score, and the error
    says why; the other metrics keep theirs.
    """
    scores: dict[str, float] = {}
    verdict: dict[str, Any] | None = None
    errors: list[str] = []
    for name, metric in metrics.items():
        try:
            if isinstance(metric, Judge):
                graded = metric.grade(question, output, expected)
                scores[name] = graded.value
                verdict = graded.to_dict()
            else:
                scores[name] = score(metric, output, expected)
        except Exception as exc:  # noqa: BLE001 - a failing example must not stop the whole run
            errors.append(f"{type(exc).__name__}: {exc}")
    return scores, "; ".join(errors) or None, verdict


def score_output(
    output: str, expected: Sequence[str], metrics: Mapping[str, Metric]
) -> tuple[dict[str, float], str | None]:
    """Score one output with every metric. Returns ``(scores, error)``.

    Like :func:`score_example` without a question, for metrics that only look
    at the two texts.
    """
    scores, error, _ = score_example("", output, expected, metrics)
    return scores, error


def judge_details(metrics: Mapping[str, Metric]) -> dict[str, Any] | None:
    """What the report says about the judge among ``metrics``, or ``None`` without one."""
    for metric in metrics.values():
        if isinstance(metric, Judge):
            return metric.describe()
    return None


def _generate(model: Model, prompt: str) -> Generation:
    detailed = getattr(model, "generate_detailed", None)
    if callable(detailed):
        generation = detailed(prompt)
        if isinstance(generation, Generation):
            return generation
    return Generation(text=model.generate(prompt))


def evaluate_example(
    example: Example, model: Model, metrics: Mapping[str, Metric]
) -> ExampleResult:
    """Generate an output for one example and score it with every metric.

    Exceptions from the model or a metric are caught and recorded on the
    result, so one bad example cannot abort a run. A model with a
    ``generate_detailed`` method (see :class:`evalbench.models.Generation`) also
    gets its stop reason and token counts recorded.
    """
    started = time.perf_counter()
    generation = Generation(text="")
    scores: dict[str, float] = {}
    error: str | None = None
    verdict: dict[str, Any] | None = None
    try:
        generation = _generate(model, example.input)
    except Exception as exc:  # noqa: BLE001 - a failing example must not stop the whole run
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ModelError):  # a refusal has no output, but it was paid for
            generation = Generation(
                text="", input_tokens=exc.input_tokens, output_tokens=exc.output_tokens
            )
    else:
        scores, error, verdict = score_example(
            example.input, generation.text, example.expected, metrics
        )
    return ExampleResult(
        id=example.id,
        input=example.input,
        expected=example.expected,
        output=generation.text,
        scores=scores,
        latency_seconds=time.perf_counter() - started,
        error=error,
        metadata=dict(example.metadata),
        truncated=generation.truncated,
        stop_reason=generation.stop_reason,
        input_tokens=generation.input_tokens,
        output_tokens=generation.output_tokens,
        judge=verdict,
    )


def generation_failed(result: ExampleResult) -> bool:
    """True if the model gave no output for this example, so there is nothing to score.

    A result with an error and an output failed in *scoring*: a metric raised,
    for example ``regex_match`` at its time limit. So did one that has a score,
    or whose error is a ``MetricError`` or the judge's ``JudgeError``, even if
    the output is empty.
    """
    return (
        result.error is not None
        and not result.output
        and not result.scores
        and not result.error.startswith(("MetricError", "JudgeError"))
    )


def rescore_result(
    result: ExampleResult, metrics: Mapping[str, Metric], example: Example | None = None
) -> ExampleResult:
    """Score a stored output again, without calling a model.

    With ``example``, its references and metadata replace the stored ones. A
    result whose generation failed has no output to score and is returned as it
    is; one whose *scoring* failed is tried again.
    """
    expected = result.expected if example is None else example.expected
    metadata = result.metadata if example is None else dict(example.metadata)
    verdict: dict[str, Any] | None = None
    if generation_failed(result):
        scores: dict[str, float] = {}
        error = result.error
    else:
        scores, error, verdict = score_example(result.input, result.output, expected, metrics)
    return ExampleResult(
        id=result.id,
        input=result.input,
        expected=tuple(expected),
        output=result.output,
        scores=scores,
        latency_seconds=result.latency_seconds,
        error=error,
        metadata=metadata,
        truncated=result.truncated,
        stop_reason=result.stop_reason,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        judge=verdict,
    )


def aggregate_scores(
    results: Sequence[ExampleResult], metric_names: Sequence[str]
) -> dict[str, float]:
    """Mean score per metric over all examples.

    A missing score counts as 0.0: every metric's if the model failed, otherwise
    that of the metric that failed. So failures lower the aggregate instead of
    being silently left out.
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
    """Confidence intervals for :func:`aggregate_scores`, counting missing scores as 0.0 too."""
    return bootstrap_means(
        {name: [result.scores.get(name, 0.0) for result in results] for name in metric_names},
        seed=seed,
    )


def group_name(metadata: Mapping[str, Any], key: str) -> str:
    """The group an example belongs to: its metadata value for ``key`` as text.

    Strings are used as they are and other JSON values in their JSON form
    (``3``, ``true``). Examples without the key go to :data:`MISSING_GROUP`.
    """
    if key not in metadata or metadata[key] is None:
        return MISSING_GROUP
    value = metadata[key]
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def group_scores(
    results: Sequence[ExampleResult], metric_names: Sequence[str], key: str
) -> dict[str, GroupSummary]:
    """Mean score per metric for each value of the metadata key ``key``.

    Groups are listed in order of first appearance. As in the overall mean, a
    missing score counts as 0.0.
    """
    members: dict[str, list[ExampleResult]] = {}
    for result in results:
        members.setdefault(group_name(result.metadata, key), []).append(result)
    return {
        name: GroupSummary(
            examples=len(group),
            errors=sum(1 for result in group if result.error is not None),
            aggregate=aggregate_scores(group, metric_names),
        )
        for name, group in members.items()
    }


def summarise(
    results: Sequence[ExampleResult],
    metric_names: Sequence[str],
    *,
    model: str,
    dataset: str,
    started_at: str,
    duration_seconds: float,
    concurrency: int,
    seed: int = DEFAULT_SEED,
    group_by: str | None = None,
    resumed: int = 0,
    rescored_from: str | None = None,
    judge: dict[str, Any] | None = None,
) -> RunResult:
    """Build a :class:`RunResult`, computing means, intervals and group means."""
    names = tuple(metric_names)
    return RunResult(
        model=model,
        dataset=dataset,
        metrics=names,
        results=tuple(results),
        started_at=started_at,
        duration_seconds=duration_seconds,
        concurrency=concurrency,
        aggregate=aggregate_scores(results, names),
        bootstrap=bootstrap_scores(results, names, seed),
        group_by=group_by,
        groups=group_scores(results, names, group_by) if group_by else {},
        resumed=resumed,
        rescored_from=rescored_from,
        judge=judge,
    )


def run_eval(
    examples: Sequence[Example],
    model: Model,
    metrics: Mapping[str, Metric],
    *,
    concurrency: int = 4,
    dataset_name: str = "",
    on_result: ProgressCallback | None = None,
    on_complete: ProgressCallback | None = None,
    seed: int = DEFAULT_SEED,
    group_by: str | None = None,
    completed: Mapping[str, ExampleResult] | None = None,
) -> RunResult:
    """Evaluate ``model`` on ``examples`` using a pool of ``concurrency`` threads.

    Results are returned in dataset order regardless of completion order.

    ``on_complete`` is called from the calling thread as soon as each example
    finishes, in completion order; use it to save partial results or show
    progress. ``on_result`` is called once per example in dataset order, so it
    waits for slow early examples.

    ``completed`` maps example ids to results from an earlier run. Those
    examples are not sent to the model again: their stored output is scored
    with ``metrics`` and neither callback is called for them. That includes a
    result whose scoring failed; one whose generation failed must be left out.

    ``seed`` drives the bootstrap confidence intervals only; it is not passed
    to the model. ``group_by`` names a metadata key for per-group means.

    If the run is interrupted (``KeyboardInterrupt``), examples that have not
    started are cancelled, the ones in flight finish and are passed to
    ``on_complete``, and the exception is raised again. A model with a ``stop``
    method, such as the ``command`` model, is told to end what it is running;
    those examples end with an error.

    Raises:
        ValueError: if ``concurrency`` is not positive.
    """
    if concurrency <= 0:
        raise ValueError("concurrency must be a positive integer")
    completed = completed or {}
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.perf_counter()
    done: dict[int, ExampleResult] = {}
    pending_indexes: list[int] = []
    for index, example in enumerate(examples):
        earlier = completed.get(example.id)
        if earlier is not None:
            done[index] = rescore_result(earlier, metrics, example)
        else:
            pending_indexes.append(index)
    reused = set(done)

    next_to_report = 0

    def report_in_order() -> None:
        nonlocal next_to_report
        while next_to_report in done:
            if on_result is not None and next_to_report not in reused:
                on_result(done[next_to_report])
            next_to_report += 1

    report_in_order()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        futures: dict[Future[ExampleResult], int] = {
            pool.submit(evaluate_example, examples[index], model, metrics): index
            for index in pending_indexes
        }
        waiting = set(futures)
        while waiting:
            finished, waiting = wait(waiting, return_when=FIRST_COMPLETED)
            for future in sorted(finished, key=lambda item: futures[item]):
                result = future.result()
                done[futures[future]] = result
                if on_complete is not None:
                    on_complete(result)
            report_in_order()
    except BaseException as exc:
        # Let the requests that are in flight finish and hand their results over
        # too: they were paid for. Examples that have not started are dropped.
        pool.shutdown(wait=False, cancel_futures=True)
        stop = getattr(model, "stop", None)
        if isinstance(exc, KeyboardInterrupt) and callable(stop):
            # A program may run for hours. Asked again in case one was just starting.
            while in_flight := [future for future in futures if not future.done()]:
                stop()
                wait(in_flight, timeout=0.5)
        pool.shutdown(wait=True)
        for future, index in futures.items():
            if index in done or future.cancelled() or future.exception() is not None:
                continue
            done[index] = future.result()
            if on_complete is not None:
                on_complete(done[index])
        raise
    pool.shutdown(wait=True)
    return summarise(
        [done[index] for index in range(len(examples))],
        tuple(metrics),
        model=model.name,
        dataset=dataset_name,
        started_at=started_at,
        duration_seconds=time.perf_counter() - started,
        concurrency=concurrency,
        seed=seed,
        group_by=group_by,
        resumed=len(reused),
        judge=judge_details(metrics),
    )
