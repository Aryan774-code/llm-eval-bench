"""Writing a run to disk as JSON and as a Markdown summary."""

from __future__ import annotations

import json
from pathlib import Path

from evalbench.runner import ExampleResult, RunResult

CELL_LIMIT = 80


def _cell(text: str, limit: int = CELL_LIMIT) -> str:
    """Make ``text`` safe for a single Markdown table cell."""
    flat = " ".join(text.split()).replace("|", "\\|")
    if len(flat) > limit:
        flat = flat[: limit - 3].rstrip() + "..."
    return flat or "-"


def _expected_cell(result: ExampleResult) -> str:
    return _cell(" / ".join(result.expected))


def render_summary_table(run: RunResult) -> str:
    """Render the aggregate scores as a Markdown table."""
    lines = ["| Metric | Mean score |", "| --- | ---: |"]
    lines.extend(f"| {name} | {run.aggregate[name]:.3f} |" for name in run.metrics)
    return "\n".join(lines)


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
        "",
        "## Per-example results",
        "",
        "| ID | Input | Expected | Output | " + " | ".join(run.metrics) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---:" for _ in run.metrics) + " |",
    ]
    for result in run.results:
        if result.error is not None:
            output = _cell(f"ERROR: {result.error}")
            scores = ["-" for _ in run.metrics]
        else:
            output = _cell(result.output)
            scores = [f"{result.scores[name]:.3f}" for name in run.metrics]
        lines.append(
            f"| {_cell(result.id)} | {_cell(result.input)} | {_expected_cell(result)} "
            f"| {output} | " + " | ".join(scores) + " |"
        )
    return "\n".join(lines) + "\n"


def write_reports(run: RunResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir`` and return both paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    markdown_path = out_dir / "report.md"
    json_path.write_text(
        json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(run), encoding="utf-8")
    return json_path, markdown_path
