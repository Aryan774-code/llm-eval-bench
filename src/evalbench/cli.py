"""Command line interface: ``evalbench run``, ``evalbench compare`` and ``evalbench metrics``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from evalbench import __version__
from evalbench.bootstrap import DEFAULT_SEED
from evalbench.compare import (
    ReportError,
    compare_reports,
    load_report,
    render_comparison,
)
from evalbench.dataset import DatasetError, load_jsonl
from evalbench.gate import ThresholdError, missed_thresholds, parse_thresholds
from evalbench.metrics import METRICS, MetricError, resolve_metrics
from evalbench.models import ModelError, build_model
from evalbench.report import write_reports
from evalbench.runner import RunResult, run_eval

DEFAULT_METRICS = "exact_match,token_f1"

EXIT_OK = 0
EXIT_EXAMPLE_ERRORS = 1
EXIT_BAD_INPUT = 2
EXIT_BELOW_THRESHOLD = 3


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``evalbench`` command."""
    parser = argparse.ArgumentParser(
        prog="evalbench",
        description="Evaluate a model's outputs on a JSONL dataset.",
    )
    parser.add_argument("--version", action="version", version=f"evalbench {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run a model over a dataset and score the outputs")
    run_cmd.add_argument("--dataset", type=Path, required=True, help="path to a JSONL dataset")
    run_cmd.add_argument(
        "--model",
        required=True,
        help="echo, rule:<rules.json>, anthropic or anthropic:<model id>",
    )
    run_cmd.add_argument(
        "--metrics",
        default=DEFAULT_METRICS,
        help=f"comma-separated metric names (default: {DEFAULT_METRICS})",
    )
    run_cmd.add_argument(
        "--concurrency", type=int, default=4, help="number of worker threads (default: 4)"
    )
    run_cmd.add_argument(
        "--limit", type=int, default=None, help="only evaluate the first N examples"
    )
    run_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports"),
        help="folder for report.json and report.md (default: reports)",
    )
    run_cmd.add_argument(
        "--system", default=None, help="system prompt (used by the anthropic model only)"
    )

    run_cmd.add_argument(
        "--fail-under",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=(
            f"exit with code {EXIT_BELOW_THRESHOLD} if the mean of METRIC is below VALUE (0 to 1); "
            "errored examples count as 0; repeatable"
        ),
    )
    run_cmd.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed for the bootstrap confidence intervals (default: {DEFAULT_SEED})",
    )

    compare_cmd = commands.add_parser(
        "compare", help="show what changed between two report.json files"
    )
    compare_cmd.add_argument("old", type=Path, help="the earlier report.json")
    compare_cmd.add_argument("new", type=Path, help="the later report.json")
    compare_cmd.add_argument(
        "--json", action="store_true", help="print JSON instead of Markdown text"
    )

    commands.add_parser("metrics", help="list the available metrics")
    return parser


def format_summary(run: RunResult) -> str:
    """Render the aggregate scores of a run as an aligned plain-text table."""
    width = max(len("metric"), *(len(name) for name in run.metrics))
    lines = [
        f"Model:    {run.model}",
        f"Dataset:  {run.dataset}",
        f"Examples: {run.total} ({run.errors} errors)",
        "",
    ]
    if run.bootstrap is None:
        lines += [f"{'metric'.ljust(width)}  mean", f"{'-' * width}  -----"]
        lines.extend(f"{name.ljust(width)}  {run.aggregate[name]:.3f}" for name in run.metrics)
        return "\n".join(lines)
    lines += [
        f"{'metric'.ljust(width)}  mean   {run.bootstrap.confidence:.0%} CI",
        f"{'-' * width}  -----  --------------",
    ]
    lines.extend(
        f"{name.ljust(width)}  {run.aggregate[name]:.3f}  {run.bootstrap.intervals[name] or 'n/a'}"
        for name in run.metrics
    )
    return "\n".join(lines)


def format_thresholds(run: RunResult, thresholds: Mapping[str, float]) -> str:
    """Render each ``--fail-under`` check as one line."""
    missed = missed_thresholds(run.aggregate, thresholds)
    lines = [
        f"{'FAIL' if name in missed else 'pass'}  {name} {run.aggregate[name]:.6g} "
        f"(minimum {minimum:g})"
        for name, minimum in thresholds.items()
    ]
    if run.errors:
        lines.append(f"note: {run.errors} of {run.total} examples errored and count as 0")
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> int:
    if args.concurrency <= 0:
        print("error: --concurrency must be a positive integer", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.limit is not None and args.limit <= 0:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        metrics = resolve_metrics([name.strip() for name in args.metrics.split(",") if name.strip()])
        thresholds = parse_thresholds(args.fail_under, list(metrics))
        examples = load_jsonl(args.dataset, limit=args.limit)
        model = build_model(args.model, system=args.system)
    except FileNotFoundError:
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except OSError as exc:
        print(f"error: cannot read dataset: {args.dataset} ({exc.strerror})", file=sys.stderr)
        return EXIT_BAD_INPUT
    except (MetricError, ThresholdError, DatasetError, ModelError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:  # before the run, so a bad path does not waste paid requests
        args.out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create --out-dir {args.out_dir} ({exc.strerror})", file=sys.stderr)
        return EXIT_BAD_INPUT

    run = run_eval(
        examples,
        model,
        metrics,
        concurrency=args.concurrency,
        dataset_name=args.dataset.as_posix(),
        seed=args.seed,
    )
    json_path, markdown_path = write_reports(run, args.out_dir)

    print(format_summary(run))
    print()
    print(f"Wrote {json_path.as_posix()}")
    print(f"Wrote {markdown_path.as_posix()}")
    if thresholds:
        print()
        print(format_thresholds(run, thresholds))
    usage = getattr(model, "usage", None)
    if usage:
        print(
            f"usage: {usage['requests']} requests, {usage['input_tokens']} input tokens, "
            f"{usage['output_tokens']} output tokens",
            file=sys.stderr,
        )
    if missed_thresholds(run.aggregate, thresholds):
        return EXIT_BELOW_THRESHOLD
    return EXIT_EXAMPLE_ERRORS if run.errors else EXIT_OK


def _compare(args: argparse.Namespace) -> int:
    try:
        comparison = compare_reports(load_report(args.old), load_report(args.new))
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.json:
        # ASCII escapes keep the JSON intact on consoles that are not UTF-8.
        print(json.dumps(comparison.to_dict(), indent=2))
    else:
        print(render_comparison(comparison))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``evalbench`` console script. Returns the exit code.

    Exit codes: 0 for a clean run, 1 if any example errored, 2 for bad input,
    3 if a ``--fail-under`` threshold was missed (whether or not examples
    errored). ``compare`` returns 0 or 2.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "metrics":
        print("\n".join(METRICS))
        return EXIT_OK
    if args.command == "compare":
        return _compare(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
