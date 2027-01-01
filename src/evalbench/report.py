"""Writing a run to disk as JSON and as a Markdown summary."""

from __future__ import annotations

import json
import os
import re
import tempfile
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


def _one_line(text: str) -> str:
    """``text`` with every run of whitespace, line breaks included, as one space."""
    return " ".join(text.split())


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


def render_group_table(run: RunResult) -> str:
    """Render the per-group means of a ``--group-by`` run as a Markdown table."""
    lines = [
        f"| {table_cell(run.group_by or 'Group')} | Examples | Errors | "
        + " | ".join(run.metrics)
        + " |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in run.metrics) + " |",
    ]
    for name, group in run.groups.items():
        means = " | ".join(f"{group.aggregate[metric]:.3f}" for metric in run.metrics)
        lines.append(f"| {table_cell(name)} | {group.examples} | {group.errors} | {means} |")
    return "\n".join(lines)


def _details(run: RunResult) -> list[str]:
    lines = [
        f"- Model: `{_one_line(run.model)}`",
        f"- Dataset: `{_one_line(run.dataset)}`",
        f"- Examples: {run.total}",
        f"- Errors: {run.errors}",
    ]
    if run.truncated:
        lines.append(
            f"- Truncated: {run.truncated} (the output was cut off at the token limit, "
            "so its scores are for a partial answer)"
        )
    if run.resumed:
        lines.append(f"- Resumed: {run.resumed} results came from an earlier, interrupted run")
    lines += [
        f"- Concurrency: {run.concurrency}",
        f"- Started (UTC): {run.started_at}",
        f"- Duration: {run.duration_seconds:.2f} s",
    ]
    usage = run.usage
    if usage:
        lines.append(
            f"- Token usage: {usage['input_tokens']} input, {usage['output_tokens']} output "
            f"over {usage['requests']} requests"
        )
    lines.append(f"- evalbench version: {run.evalbench_version}")
    if run.rescored_from:
        lines.append(f"- Rescored from a report written by evalbench {run.rescored_from}")
    return lines


def _group_section(run: RunResult) -> list[str]:
    if not run.group_by:
        return []
    return [
        "",
        f"## Scores by `{_one_line(run.group_by)}`",
        "",
        "Mean per group. A score that is missing because of an error counts as 0.",
        "",
        render_group_table(run),
    ]


def _judge_section(run: RunResult) -> list[str]:
    judge = run.judge
    if not judge:
        return []
    usage = judge.get("usage") or {}
    budget = judge.get("budget")
    scale = judge.get("scale") or {}
    budget_note = "no budget" if budget is None else f"budget {budget}"
    rubric = (
        f"- Rubric version: {judge.get('rubric_version')} "
        f"(SHA-256 `{str(judge.get('rubric_sha256'))[:16]}`; the text is in `report.json`)"
    )
    requests = (
        f"- Requests sent: {judge.get('calls')} ({budget_note}); "
        f"verdicts from the cache: {judge.get('cache_hits')}; "
        f"examples without a verdict: {judge.get('failures')}"
    )
    tokens = (
        f"- Judge token usage: {usage.get('input_tokens', 0)} input, "
        f"{usage.get('output_tokens', 0)} output"
    )
    return [
        "",
        "## Judge",
        "",
        "The `llm_judge` scores were given by a model. **They are not repeatable:** the same",
        "outputs can get other scores in another run, with another judge model or after the",
        "prompt or rubric changes. Verdicts that were cached are reused as they are.",
        "",
        f"- Judge model: `{_one_line(str(judge.get('model')))}`",
        f"- Prompt version: {judge.get('prompt_version')}",
        rubric,
        f"- Scale: {scale.get('min')} to {scale.get('max')}, reported as 0 to 1",
        requests,
        tokens,
    ]


def render_markdown(run: RunResult) -> str:
    """Render a full Markdown report: run details, aggregates and every example."""
    lines = [
        "# Evaluation report",
        "",
        *_details(run),
        "",
        "## Aggregate scores",
        "",
        "Mean over all examples. A score that is missing because of an error counts as 0.",
        "",
        render_summary_table(run),
        *_interval_note(run),
        *_group_section(run),
        *_judge_section(run),
        "",
        "## Per-example results",
        "",
        "| ID | Input | Expected | Output | " + " | ".join(run.metrics) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---:" for _ in run.metrics) + " |",
    ]
    for result in run.results:
        if result.error is not None:
            output = table_cell(f"ERROR: {result.error}")
        else:
            output = table_cell(("[truncated] " if result.truncated else "") + result.output)
        scores = [
            f"{result.scores[name]:.3f}" if name in result.scores else "-" for name in run.metrics
        ]
        lines.append(
            f"| {table_cell(result.id)} | {table_cell(result.input)} | {_expected_cell(result)} "
            f"| {output} | " + " | ".join(scores) + " |"
        )
    return "\n".join(lines) + "\n"


class OutputError(OSError):
    """Raised when the output folder cannot take the report files."""


REPORT_FILES = ("report.json", "report.md")


def check_output_dir(out_dir: Path, names: tuple[str, ...] = REPORT_FILES) -> None:
    """Make sure the files in ``names`` can be written into ``out_dir``.

    Called before a run starts, so that a bad path does not waste the run. The
    folder is created if needed. A file is created and removed again to prove
    that the folder is writable, and each name is checked for something in the
    way: a folder of that name, or a file that cannot be replaced.

    Raises:
        OutputError: with a message that names the problem.
    """
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError(f"cannot create --out-dir {out_dir} ({exc.strerror})") from exc
    try:
        handle, probe = tempfile.mkstemp(prefix=".evalbench-", suffix=".tmp", dir=out_dir)
        os.close(handle)
        os.unlink(probe)
    except OSError as exc:
        raise OutputError(f"cannot write to --out-dir {out_dir} ({exc.strerror})") from exc
    for name in names:
        target = out_dir / name
        if target.is_dir():
            raise OutputError(f"cannot write {target.as_posix()}: a folder with that name exists")
        if target.exists() and not os.access(target, os.W_OK):
            raise OutputError(f"cannot write {target.as_posix()}: the file is read-only")


def _write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so that a failure leaves any earlier file intact."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", errors="backslashreplace")
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def write_reports(run: RunResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir`` and return both paths.

    Text that UTF-8 cannot encode (a lone surrogate, from an escape such as
    ``\\ud83d`` in a dataset) is written as that same escape. Each file is
    written to a temporary name first and then moved into place.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    markdown_path = out_dir / "report.md"
    _write_atomically(json_path, json.dumps(run.to_dict(), indent=2, ensure_ascii=False) + "\n")
    _write_atomically(markdown_path, render_markdown(run))
    return json_path, markdown_path
