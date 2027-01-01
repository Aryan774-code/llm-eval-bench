from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from evalbench.compare import compare_reports, load_report
from evalbench.dataset import Example
from evalbench.metrics import MetricError, exact_match, resolve_metrics
from evalbench.models import EchoModel, RuleModel
from evalbench.report import write_reports
from evalbench.runner import (
    ExampleResult,
    aggregate_scores,
    evaluate_example,
    generation_failed,
    run_eval,
)

METRICS = resolve_metrics(["exact_match", "token_f1"])


def example(id_: str, input_: str, *expected: str) -> Example:
    return Example(id=id_, input=input_, expected=tuple(expected))


class FailingModel:
    """Raises on prompts that contain the word 'boom'."""

    name = "failing"

    def generate(self, prompt: str) -> str:
        if "boom" in prompt:
            raise RuntimeError("model exploded")
        return prompt


class SlowReverseOrderModel:
    """Finishes later prompts first, to check that result order is preserved."""

    name = "slow"

    def generate(self, prompt: str) -> str:
        time.sleep(0.05 * (3 - int(prompt)))
        return prompt


class ConcurrencyProbe:
    """Records how many calls are in flight at the same time."""

    name = "probe"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0

    def generate(self, prompt: str) -> str:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
        time.sleep(0.05)
        with self._lock:
            self._active -= 1
        return prompt


def test_evaluate_example_scores_every_metric():
    result = evaluate_example(example("a", "paris", "Paris"), EchoModel(), METRICS)
    assert result.output == "paris"
    assert result.scores == {"exact_match": 1.0, "token_f1": 1.0}
    assert result.error is None
    assert result.latency_seconds >= 0


def test_evaluate_example_records_model_errors():
    result = evaluate_example(example("a", "boom", "x"), FailingModel(), METRICS)
    assert result.error == "RuntimeError: model exploded"
    assert result.scores == {}
    assert result.output == ""


def test_evaluate_example_records_metric_errors_and_keeps_the_output():
    metrics = resolve_metrics(["regex_match"])
    result = evaluate_example(example("a", "text", "(unclosed"), EchoModel(), metrics)
    assert result.error is not None and result.error.startswith("MetricError")
    assert result.output == "text"
    assert result.scores == {}


def test_run_eval_aggregates_means():
    model = RuleModel([("france", "Paris"), ("japan", "Kyoto")])
    examples = [example("fr", "capital of france", "Paris"), example("jp", "capital of japan", "Tokyo")]
    run = run_eval(examples, model, METRICS, dataset_name="demo.jsonl")

    assert run.total == 2
    assert run.errors == 0
    assert run.model == "rule"
    assert run.dataset == "demo.jsonl"
    assert run.metrics == ("exact_match", "token_f1")
    assert run.aggregate == {"exact_match": 0.5, "token_f1": 0.5}


def test_run_eval_counts_errors_as_zero_and_keeps_going():
    examples = [example("ok", "fine", "fine"), example("bad", "boom", "boom")]
    run = run_eval(examples, FailingModel(), METRICS)

    assert run.errors == 1
    assert [result.error is None for result in run.results] == [True, False]
    assert run.aggregate["exact_match"] == 0.5


def test_run_eval_preserves_dataset_order_under_concurrency():
    examples = [example(str(n), str(n), str(n)) for n in range(4)]
    seen: list[str] = []
    run = run_eval(
        examples,
        SlowReverseOrderModel(),
        METRICS,
        concurrency=4,
        on_result=lambda result: seen.append(result.id),
    )
    assert [result.id for result in run.results] == ["0", "1", "2", "3"]
    assert seen == ["0", "1", "2", "3"]


def test_run_eval_actually_runs_in_parallel_up_to_the_limit():
    examples = [example(str(n), "x", "x") for n in range(6)]
    probe = ConcurrencyProbe()
    run_eval(examples, probe, METRICS, concurrency=3)
    assert 2 <= probe.peak <= 3

    serial = ConcurrencyProbe()
    run_eval(examples, serial, METRICS, concurrency=1)
    assert serial.peak == 1


def test_run_eval_rejects_non_positive_concurrency():
    with pytest.raises(ValueError):
        run_eval([example("a", "x", "x")], EchoModel(), METRICS, concurrency=0)


def test_aggregate_scores_on_no_results():
    assert aggregate_scores([], ["exact_match"]) == {"exact_match": 0.0}


def test_run_result_serialises_to_plain_data():
    run = run_eval([example("a", "x", "x", "y")], EchoModel(), METRICS)
    data = run.to_dict()
    assert data["examples"] == 1
    assert data["results"][0]["expected"] == ["x", "y"]
    assert data["aggregate"] == {"exact_match": 1.0, "token_f1": 1.0}
    assert isinstance(run.results[0], ExampleResult)


def _broken(prediction: str, reference: str) -> float:
    raise MetricError("this metric is broken")


def _also_broken(prediction: str, reference: str) -> float:
    raise RuntimeError("so is this one")


def test_a_failing_metric_leaves_the_other_scores() -> None:
    """Before, one failed metric counted as 0 for every metric of the example."""
    metrics = {"broken": _broken, "exact_match": exact_match, "also_broken": _also_broken}
    run = run_eval([example("1", "a", "a"), example("2", "b", "x")], EchoModel(), metrics)
    assert [result.scores for result in run.results] == [{"exact_match": 1.0}, {"exact_match": 0.0}]
    assert run.results[0].error == (
        "MetricError: this metric is broken; RuntimeError: so is this one"
    )
    assert run.errors == 2
    assert run.aggregate == {"broken": 0.0, "exact_match": 0.5, "also_broken": 0.0}


def test_an_empty_output_with_a_score_was_generated() -> None:
    """Its scoring failed, so a resume must not ask the model again."""
    run = run_eval(
        [example("1", "", "a")], EchoModel(), {"also_broken": _also_broken, "exact_match": exact_match}
    )
    (result,) = run.results
    assert result.output == "" and result.error is not None
    assert not generation_failed(result)


def test_reports_and_comparisons_show_the_scores_that_were_given(tmp_path: Path) -> None:
    examples = [example("1", "a", "a"), example("2", "b", "x")]
    partial = run_eval(examples, EchoModel(), {"broken": _broken, "exact_match": exact_match})
    json_path, markdown_path = write_reports(partial, tmp_path / "partial")
    row = next(line for line in markdown_path.read_text("utf-8").splitlines() if line.startswith("| 1 |"))
    assert row.endswith("| ERROR: MetricError: this metric is broken | - | 1.000 |")

    report = load_report(json_path)
    assert report.rows["1"].scores == {"exact_match": 1.0}
    comparison = compare_reports(report, report)
    assert comparison.aggregate["exact_match"].old == 0.5
    assert comparison.whole_reports["exact_match"].new == 0.5
    assert comparison.aggregate["broken"].old == 0.0
