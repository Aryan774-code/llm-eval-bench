"""Writing a run to disk as JSON and as a Markdown summary."""

from __future__ import annotations

import json
import re
from pathlib import Path

from evalbench.runner import ExampleResult, RunResult

CELL_LIMIT = 80
_PIPE_RE = re.compile(r"(\\*)\|")


def table_cell(text: str, limit: int | None = CELL_LIMIT) -> str:
    """Make ``text`` safe for a single Markdown table cell.

    Backslashes in front of a pipe are doubled before the pipe is escaped.
    Otherwise the text ``\\|`` would become an escaped backslash followed by a
    pipe that ends the cell.
    """
    flat = " ".join(text.split())
    if limit is not None and len(flat) > limit:
        flat = flat[: limit - 3].rstrip() + "..."
    return _PIPE_RE.sub(lambda match: match[1] * 2 + "\\|", flat) or "-"


def _expected_cell(result: ExampleResult) -> str:
    return table_cell(" / ".join(result.expected))


def render_summary_table(run: RunResult) -> str:
    """Render the aggregate scores as a Markdown table."""
    if run.bootstrap is None:
        lines = ["| Metric | Mean score |", "| --- | ---: |"]
        lines.extend(f"| {name} | {run.aggregate[name]:.3f} |" for name in run.metrics)
        return "\n".join(lines)
    lines = [
        f"| Metric | Mean score | {run.bootstrap.confidence:.0%} CI |",
        "| --- | ---: | :---: |",
    ]
    lines.extend(
        f"| {name} | {run.aggregate[name]:.3f} | {run.bootstrap.intervals[name] or 'n/a'} |"
        for name in run.metrics
    )
    return "\n".join(lines)


def _interval_note(run: RunResult) -> list[str]:
    if run.bootstrap is None:
        return []
    if run.total < 2:
        return ["", "A confidence interval needs at least two examples."]
    return [
        "",
        f"CI: percentile bootstrap, {run.bootstrap.resamples} resamples, seed {run.bootstrap.seed}.",
    ]


def render_markdown(run: RunResult) -> str:
    """Render a full Markdown report: run details, aggregates and every example."""
    lines = [
        "# Evaluation report",
        "",
        f"- Model: `{run.model}`",
        f"- Dataset: `{run.dataset}`",
        f"- Examples: {run.total}",
        f"- Errors: {run.errors}",
        f"- Concurrency: {run.concurrency}",
        f"- Started (UTC): {run.started_at}",
        f"- Duration: {run.duration_seconds:.2f} s",
        "",
        "## Aggregate scores",
        "",
        "Mean over all examples. An example that errored counts as 0 for every metric.",
        "",
        render_summary_table(run),
        *_interval_note(run),
        "",
        "## Per-example results",
        "",
        "| ID | Input | Expected | Output | " + " | ".join(run.metrics) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---:" for _ in run.metrics) + " |",
    ]
    for result in run.results:
        if result.error is not None:
            output = table_cell(f"ERROR: {result.error}")
            scores = ["-" for _ in run.metrics]
        else:
            output = table_cell(result.output)
            scores = [f"{result.scores[name]:.3f}" for name in run.metrics]
        lines.append(
            f"| {table_cell(result.id)} | {table_cell(result.input)} | {_expected_cell(result)} "
            f"| {output} | " + " | ".join(scores) + " |"
        )
    return "\n".join(lines) + "\n"


def write_reports(run: RunResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir`` and return both paths.

    Text that UTF-8 cannot encode (a lone surrogate, from an escape such as
    ``\\ud83d`` in a dataset) is written as that same escape.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    markdown_path = out_dir / "report.md"
    json_path.write_text(
        json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        errors="backslashreplace",
    )
    markdown_path.write_text(
        render_markdown(run), encoding="utf-8", errors="backslashreplace"
    )
    return json_path, markdown_path
