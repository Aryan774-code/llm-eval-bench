"""Command line interface: ``evalbench run --dataset ... --model ... --metrics ...``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from evalbench import __version__
from evalbench.dataset import DatasetError, load_jsonl
from evalbench.metrics import METRICS, MetricError, resolve_metrics
from evalbench.models import ModelError, build_model
from evalbench.report import write_reports
from evalbench.runner import RunResult, run_eval

DEFAULT_METRICS = "exact_match,token_f1"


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
        f"{'metric'.ljust(width)}  mean",
        f"{'-' * width}  -----",
    ]
    lines.extend(f"{name.ljust(width)}  {run.aggregate[name]:.3f}" for name in run.metrics)
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> int:
    if args.concurrency <= 0:
        print("error: --concurrency must be a positive integer", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit <= 0:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return 2
    try:
        metrics = resolve_metrics([name.strip() for name in args.metrics.split(",") if name.strip()])
        examples = load_jsonl(args.dataset, limit=args.limit)
        model = build_model(args.model, system=args.system)
    except FileNotFoundError:
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return 2
    except (MetricError, DatasetError, ModelError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    run = run_eval(
        examples,
        model,
        metrics,
        concurrency=args.concurrency,
        dataset_name=args.dataset.as_posix(),
    )
    json_path, markdown_path = write_reports(run, args.out_dir)

    print(format_summary(run))
    print()
    print(f"Wrote {json_path.as_posix()}")
    print(f"Wrote {markdown_path.as_posix()}")
    usage = getattr(model, "usage", None)
    if usage:
        print(
            f"usage: {usage['requests']} requests, {usage['input_tokens']} input tokens, "
            f"{usage['output_tokens']} output tokens",
            file=sys.stderr,
        )
    return 1 if run.errors else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``evalbench`` console script. Returns the exit code.

    Exit codes: 0 for a clean run, 1 if any example errored, 2 for bad input.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "metrics":
        print("\n".join(METRICS))
        return 0
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
