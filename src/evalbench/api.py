"""One function for people who would rather import than run a command."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from evalbench.bootstrap import DEFAULT_SEED
from evalbench.dataset import Example, load_jsonl
from evalbench.judge import Judge
from evalbench.metrics import resolve_metrics
from evalbench.models import Model, build_model
from evalbench.report import write_reports
from evalbench.runner import RunResult, run_eval, validate_examples

DEFAULT_METRICS = ("exact_match", "token_f1")


def evaluate(
    dataset: str | Path | Sequence[Example],
    model: str | Model,
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    concurrency: int = 4,
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
    group_by: str | None = None,
    out_dir: str | Path | None = None,
    judge: Judge | None = None,
    system: str | None = None,
    max_tokens: int | None = None,
    base_url: str | None = None,
) -> RunResult:
    """Run ``model`` over ``dataset``, score the outputs and return the run.

    This is what ``evalbench run`` does, without the printing, the exit codes
    and ``--resume``.

    Args:
        dataset: the path of a JSONL dataset, or examples that are already loaded.
        model: a ``--model`` spec such as ``"echo"``, ``"rule:rules.json"`` or
            ``"command:docuquery.json"``, or any object with a ``name`` and a
            ``generate(prompt)`` method.
        metrics: metric names. ``"llm_judge"`` needs ``judge``.
        concurrency: number of worker threads.
        limit: only the first ``limit`` examples of a dataset file.
        seed: seed of the bootstrap confidence intervals.
        group_by: a dataset field to report means per value of.
        out_dir: if given, ``report.json`` and ``report.md`` are written there.
        judge: the :class:`evalbench.judge.Judge` behind the ``llm_judge`` metric.
        system: system prompt, for an ``anthropic`` model spec.
        max_tokens: reply length limit, for an ``anthropic`` model spec.
        base_url: Messages API address, for an ``anthropic`` model spec.

    Returns:
        The :class:`evalbench.runner.RunResult`. Its ``to_dict()`` is the
        content of ``report.json``, the shape documented in docs/integration.md.

    Raises:
        FileNotFoundError: if the dataset file does not exist.
        evalbench.dataset.DatasetError: if the dataset is malformed.
        evalbench.metrics.MetricError: for an unknown metric name.
        evalbench.models.ModelError: if the model cannot be built.
        OSError: if the reports cannot be written.
    """
    resolved = resolve_metrics(list(metrics), judge)
    if isinstance(dataset, (str, Path)):
        path = Path(dataset)
        examples: Sequence[Example] = load_jsonl(path, limit=limit)
        name = path.as_posix()
        source = path.name
    else:
        examples = list(dataset)[:limit] if limit is not None else list(dataset)
        name = source = "examples"
    validate_examples(examples, list(resolved), source)
    if isinstance(model, str):
        model = build_model(model, system=system, max_tokens=max_tokens, base_url=base_url)
    run = run_eval(
        examples,
        model,
        resolved,
        concurrency=concurrency,
        dataset_name=name,
        seed=seed,
        group_by=group_by,
    )
    if out_dir is not None:
        write_reports(run, Path(out_dir))
    return run
