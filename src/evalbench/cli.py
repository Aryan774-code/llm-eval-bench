"""Command line interface: ``evalbench run``, ``rescore``, ``compare``, ``calibrate``, ``metrics``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evalbench import __version__
from evalbench.bootstrap import DEFAULT_SEED
from evalbench.calibration import calibrate, load_calibration, render_calibration
from evalbench.compare import (
    ReportError,
    compare_reports,
    load_report,
    render_comparison,
)
from evalbench.dataset import DatasetError, Example, load_jsonl
from evalbench.gate import ThresholdError, missed_thresholds, parse_thresholds
from evalbench.judge import (
    DEFAULT_CACHE_DIR,
    DEFAULT_JUDGE_MODEL,
    JUDGE_MODEL_ENV_VAR,
    AnthropicJudgeBackend,
    Judge,
    JudgeError,
    JudgePlan,
    read_rubric,
)
from evalbench.metrics import (
    DEFAULT_REGEX_TIMEOUT,
    JUDGE_METRIC,
    MAX_REGEX_TIMEOUT,
    METRICS,
    Metric,
    MetricError,
    resolve_metrics,
    set_regex_timeout,
)
from evalbench.models import (
    BASE_URL_ENV_VAR,
    DEFAULT_MAX_TOKENS,
    AnthropicModel,
    Model,
    ModelError,
    build_model,
)
from evalbench.partial import (
    RESULTS_FILE,
    PartialResultsError,
    PartialWriter,
    load_partial,
    run_settings,
)
from evalbench.report import REPORT_FILES, OutputError, check_output_dir, write_reports
from evalbench.rescore import load_run, read_report, rescore_report
from evalbench.runner import (
    SCHEMA_VERSION,
    ExampleResult,
    RunResult,
    generation_failed,
    run_eval,
    validate_examples,
)

DEFAULT_METRICS = "exact_match,token_f1"

EXIT_OK = 0
EXIT_EXAMPLE_ERRORS = 1
EXIT_BAD_INPUT = 2
EXIT_BELOW_THRESHOLD = 3
EXIT_INTERRUPTED = 130


def _add_scoring_options(command: argparse.ArgumentParser) -> None:
    """Options shared by ``run`` and ``rescore``."""
    command.add_argument(
        "--group-by",
        default=None,
        metavar="KEY",
        help="also report mean scores per value of this dataset field (for example: category)",
    )
    command.add_argument(
        "--fail-under",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=(
            f"exit with code {EXIT_BELOW_THRESHOLD} if the mean of METRIC is below VALUE (0 to 1); "
            "scores missing because of an error count as 0; repeatable"
        ),
    )
    command.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"seed for the bootstrap confidence intervals (default: {DEFAULT_SEED})",
    )
    command.add_argument(
        "--regex-timeout",
        type=float,
        default=DEFAULT_REGEX_TIMEOUT,
        metavar="SECONDS",
        help=(
            "stop a regex_match search after this many seconds and record the example as an "
            f"error (default: {DEFAULT_REGEX_TIMEOUT:g}); 0 switches the limit off and matches "
            "in-process, which is faster"
        ),
    )


def _add_judge_options(command: argparse.ArgumentParser, *, always: bool = False) -> None:
    """Options of the ``llm_judge`` metric, shared by ``run``, ``rescore`` and ``calibrate``."""
    only = "" if always else " (llm_judge metric only)"
    command.add_argument(
        "--judge-model",
        default=None,
        metavar="MODEL",
        help=(
            f"model id of the judge{only}; default: the {JUDGE_MODEL_ENV_VAR} environment "
            f"variable, then {DEFAULT_JUDGE_MODEL}"
        ),
    )
    command.add_argument(
        "--judge-rubric",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"text file with a rubric to use instead of the built-in one{only}",
    )
    command.add_argument(
        "--judge-cache",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        metavar="DIR",
        help=(
            "folder where verdicts are kept, so the same answer is never judged twice "
            f"(default: {DEFAULT_CACHE_DIR.as_posix()})"
        ),
    )
    command.add_argument(
        "--judge-budget",
        type=int,
        default=None,
        metavar="N",
        help=(
            "send at most N requests to the judge; examples that are left get an error "
            "instead of a score (default: no limit)"
        ),
    )
    command.add_argument(
        "--judge-dry-run",
        action="store_true",
        help="print how many judge requests would be sent, send nothing and exit",
    )
    _add_base_url_option(command, "the judge" if always else "the anthropic model and the judge")


def _add_base_url_option(command: argparse.ArgumentParser, used_by: str) -> None:
    command.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help=(
            f"address of the Messages API for {used_by}, for example a local gateway "
            f"(default: the {BASE_URL_ENV_VAR} environment variable, then the SDK's default)"
        ),
    )


_JSON_HELP = (
    "print one JSON object on stdout and nothing else there; messages still go to stderr "
    "(see docs/integration.md)"
)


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
        help="echo, rule:<rules.json>, anthropic, anthropic:<model id> or command:<command.json>",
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
        help=f"folder for report.json, report.md and {RESULTS_FILE} (default: reports)",
    )
    run_cmd.add_argument(
        "--system", default=None, help="system prompt (used by the anthropic model only)"
    )
    run_cmd.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "longest reply to ask for, in tokens (anthropic model only; "
            f"default: {DEFAULT_MAX_TOKENS}). A reply cut off at this limit is marked as truncated"
        ),
    )
    run_cmd.add_argument(
        "--resume",
        action="store_true",
        help=(
            f"continue an interrupted run: reuse the outputs saved in {RESULTS_FILE} in "
            "--out-dir and only call the model for the examples that are missing or errored"
        ),
    )
    run_cmd.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="print one line per finished example on stderr (default: only on a terminal)",
    )
    run_cmd.add_argument("--json", action="store_true", help=_JSON_HELP)
    _add_scoring_options(run_cmd)
    _add_judge_options(run_cmd)

    rescore_cmd = commands.add_parser(
        "rescore", help="score the outputs in a report.json again, without calling a model"
    )
    rescore_cmd.add_argument("report", type=Path, help="the report.json to score again")
    rescore_cmd.add_argument(
        "--metrics",
        default=None,
        help="comma-separated metric names (default: the metrics of the report)",
    )
    rescore_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="folder for the new report.json and report.md (default: 'rescored' beside the report)",
    )
    rescore_cmd.add_argument("--json", action="store_true", help=_JSON_HELP)
    _add_scoring_options(rescore_cmd)
    _add_judge_options(rescore_cmd)

    compare_cmd = commands.add_parser(
        "compare", help="show what changed between two report.json files"
    )
    compare_cmd.add_argument("old", type=Path, help="the earlier report.json")
    compare_cmd.add_argument("new", type=Path, help="the later report.json")
    compare_cmd.add_argument(
        "--json", action="store_true", help="print JSON instead of Markdown text"
    )

    calibrate_cmd = commands.add_parser(
        "calibrate",
        help="run the llm_judge metric over hand-scored answers and report how well it agrees",
    )
    calibrate_cmd.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="a calibration set of your own (default: the set that ships with evalbench)",
    )
    calibrate_cmd.add_argument("--json", action="store_true", help=_JSON_HELP)
    _add_judge_options(calibrate_cmd, always=True)

    metrics_cmd = commands.add_parser("metrics", help="list the available metrics")
    metrics_cmd.add_argument("--json", action="store_true", help=_JSON_HELP)
    return parser


def format_summary(run: RunResult) -> str:
    """Render the aggregate scores of a run as an aligned plain-text table."""
    width = max(len("metric"), *(len(name) for name in run.metrics))
    lines = [
        f"Model:    {run.model}",
        f"Dataset:  {run.dataset}",
        f"Examples: {run.total} ({run.errors} errors)",
    ]
    if run.truncated:
        lines.append(f"Truncated: {run.truncated} (output cut off at the token limit)")
    if run.resumed:
        lines.append(f"Resumed:  {run.resumed} results reused from an earlier run")
    lines.append("")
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


def format_groups(run: RunResult) -> str:
    """Render the per-group means of a ``--group-by`` run as an aligned table."""
    header = [run.group_by or "group", "examples", "errors", *run.metrics]
    rows = [
        [
            " ".join(name.split()) or "-",
            str(group.examples),
            str(group.errors),
            *(f"{group.aggregate[metric]:.3f}" for metric in run.metrics),
        ]
        for name, group in run.groups.items()
    ]
    widths = [max(len(row[column]) for row in (header, *rows)) for column in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        first, *rest = (cell for cell in cells)
        padded = [first.ljust(widths[0])]
        padded += [cell.rjust(width) for cell, width in zip(rest, widths[1:])]
        return "  ".join(padded).rstrip()

    return "\n".join([line(header), line(["-" * width for width in widths]), *map(line, rows)])


def format_thresholds(run: RunResult, thresholds: Mapping[str, float]) -> str:
    """Render each ``--fail-under`` check as one line."""
    missed = missed_thresholds(run.aggregate, thresholds)
    lines = [
        f"{'FAIL' if name in missed else 'pass'}  {name} {run.aggregate[name]:.6g} "
        f"(minimum {minimum:g})"
        for name, minimum in thresholds.items()
    ]
    if run.errors:
        lines.append(f"note: {run.errors} of {run.total} examples errored; their missing scores count as 0")
    return "\n".join(lines)


def _metric_names(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def _build_judge(args: argparse.Namespace, names: Sequence[str]) -> Judge | None:
    """The judge for a command, or ``None`` if ``llm_judge`` is not among ``names``.

    With ``--judge-dry-run`` the judge has no backend: it can read its cache
    and count, and needs neither a key nor the SDK.

    Raises:
        JudgeError: if a judge option is unusable.
    """
    if JUDGE_METRIC not in names:
        if args.judge_dry_run:
            raise JudgeError(
                f"--judge-dry-run counts the requests of the {JUDGE_METRIC} metric, "
                "which is not among --metrics"
            )
        return None
    if args.judge_budget is not None and args.judge_budget < 0:
        raise JudgeError("--judge-budget must be 0 or a positive integer")
    model = args.judge_model or os.environ.get(JUDGE_MODEL_ENV_VAR) or DEFAULT_JUDGE_MODEL
    rubric = read_rubric(args.judge_rubric) if args.judge_rubric is not None else None
    backend = (
        None if args.judge_dry_run else AnthropicJudgeBackend(model, base_url=args.base_url)
    )
    return Judge(
        backend, model=model, rubric=rubric, cache_dir=args.judge_cache, budget=args.judge_budget
    )


def _print_json(data: Mapping[str, object]) -> None:
    # ASCII escapes keep the JSON intact on consoles that are not UTF-8.
    print(json.dumps(data, indent=2))


def _dry_run(plan: JudgePlan, judge: Judge, command: str, as_json: bool) -> int:
    """Print the count of ``--judge-dry-run``. Nothing was sent."""
    if as_json:
        _print_json({
            "schema_version": SCHEMA_VERSION,
            "command": command,
            "dry_run": True,
            "judge_model": judge.model,
            **plan.to_dict(),
        })
    else:
        print(plan.describe())
        print("dry run: nothing was sent")
    return EXIT_OK


def _announce(plan: JudgePlan, judge: Judge) -> None:
    """Say on stderr what the judge is about to cost, before anything is sent."""
    print(f"{plan.describe()} (model {judge.model})", file=sys.stderr)
    if not plan.within_budget:
        print(
            f"warning: the judge budget of {plan.budget} may not cover this run; examples "
            "left over get an error, not a score. Run again with a larger --judge-budget to "
            "fill them in from the cache and new requests",
            file=sys.stderr,
        )


def _finish(
    run: RunResult,
    out_dir: Path,
    thresholds: Mapping[str, float],
    *,
    command: str = "run",
    as_json: bool = False,
) -> int:
    """Write the reports, print the summary and work out the exit code."""
    try:
        json_path, markdown_path = write_reports(run, out_dir)
    except OSError as exc:
        print(f"error: cannot write the report in {out_dir} ({exc})", file=sys.stderr)
        return EXIT_BAD_INPUT

    missed = missed_thresholds(run.aggregate, thresholds)
    if missed:
        code = EXIT_BELOW_THRESHOLD
    else:
        code = EXIT_EXAMPLE_ERRORS if run.errors else EXIT_OK
    if as_json:
        _print_json({
            **run.to_dict(),
            "command": command,
            "exit_code": code,
            "report_files": {"json": json_path.as_posix(), "markdown": markdown_path.as_posix()},
            "thresholds": [
                {
                    "metric": name,
                    "minimum": minimum,
                    "value": run.aggregate[name],
                    "passed": name not in missed,
                }
                for name, minimum in thresholds.items()
            ],
        })
    else:
        print(format_summary(run))
        if run.group_by:
            print()
            print(format_groups(run))
        print()
        print(f"Wrote {json_path.as_posix()}")
        print(f"Wrote {markdown_path.as_posix()}")
        if thresholds:
            print()
            print(format_thresholds(run, thresholds))
    if run.judge:
        print(
            f"judge: {run.judge['calls']} requests sent, {run.judge['cache_hits']} verdicts "
            f"from the cache, {run.judge['failures']} examples without a verdict; "
            "judged scores are not repeatable",
            file=sys.stderr,
        )
    if run.truncated:
        print(
            f"warning: {run.truncated} of {run.total} outputs were cut off at the token limit; "
            "their scores are for partial answers (raise --max-tokens)",
            file=sys.stderr,
        )
    usage = run.usage
    if usage:
        print(
            f"usage: {usage['requests']} requests, {usage['input_tokens']} input tokens, "
            f"{usage['output_tokens']} output tokens",
            file=sys.stderr,
        )
    return code


def _set_regex_timeout(seconds: float) -> bool:
    """Apply ``--regex-timeout``. Prints an error and returns False if it is unusable."""
    try:
        set_regex_timeout(seconds)
    except ValueError:
        print(
            "error: --regex-timeout must be 0 or a positive number of seconds "
            f"(at most {MAX_REGEX_TIMEOUT:g})",
            file=sys.stderr,
        )
        return False
    return True


def _model_without_key(args: argparse.Namespace) -> Model:
    """The model of ``run``, for its name and settings only: no key and no SDK is needed."""
    kind, _, model_id = args.model.partition(":")
    if kind == "anthropic":
        return AnthropicModel(model_id or None, client=object())
    return build_model(args.model)


def _settings(args: argparse.Namespace, model: Model) -> dict[str, Any]:
    """What a saved result must have been made with to be reused by ``--resume``."""
    return run_settings(
        model.name, args.system, args.max_tokens, getattr(model, "fingerprint", None)
    )


def _load_earlier(args: argparse.Namespace, model: Model) -> dict[str, ExampleResult]:
    """The results in ``--out-dir`` of an earlier run with the same settings."""
    return load_partial(args.out_dir / RESULTS_FILE, _settings(args, model))


def _reusable(
    examples: Sequence[Example], earlier: Mapping[str, ExampleResult]
) -> dict[str, ExampleResult]:
    """The results for examples that are still in the dataset, with the same input."""
    inputs = {example.id: example.input for example in examples}
    return {id_: result for id_, result in earlier.items() if inputs.get(id_) == result.input}


def _plan(
    judge: Judge, examples: Sequence[Example], completed: Mapping[str, ExampleResult]
) -> JudgePlan:
    """Count the judge requests of a run that reuses the outputs of ``completed``.

    They are judged with the references of the dataset. The answers to the other
    examples do not exist yet, so each of those counts as one request.
    """
    known = [
        (example.input, completed[example.id].output, example.expected)
        for example in examples
        if example.id in completed
    ]
    return judge.plan(known, unknown=len(examples) - len(known))


def _run(args: argparse.Namespace) -> int:
    if not _set_regex_timeout(args.regex_timeout):
        return EXIT_BAD_INPUT
    if args.concurrency <= 0:
        print("error: --concurrency must be a positive integer", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.limit is not None and args.limit <= 0:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.max_tokens is not None and args.max_tokens <= 0:
        print("error: --max-tokens must be a positive integer", file=sys.stderr)
        return EXIT_BAD_INPUT
    results_path = args.out_dir / RESULTS_FILE
    try:
        names = _metric_names(args.metrics)
        judge = _build_judge(args, names)
        metrics = resolve_metrics(names, judge)
        thresholds = parse_thresholds(args.fail_under, list(metrics))
        examples = load_jsonl(args.dataset, limit=args.limit)
        validate_examples(examples, list(metrics), args.dataset.name)
        if judge is not None and args.judge_dry_run:
            earlier = _load_earlier(args, _model_without_key(args)) if args.resume else {}
            plan = _plan(judge, examples, _reusable(examples, earlier))
            return _dry_run(plan, judge, "run", args.json)
        # Before the model is built or called, so a bad path does not waste paid requests.
        check_output_dir(args.out_dir, (*REPORT_FILES, RESULTS_FILE))
        model = build_model(
            args.model, system=args.system, max_tokens=args.max_tokens, base_url=args.base_url
        )
        earlier = _load_earlier(args, model) if args.resume else {}
    except FileNotFoundError:
        print(f"error: dataset not found: {args.dataset}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except OutputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except OSError as exc:
        print(f"error: cannot read dataset: {args.dataset} ({exc.strerror})", file=sys.stderr)
        return EXIT_BAD_INPUT
    except (MetricError, ThresholdError, DatasetError, ModelError, PartialResultsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    completed = _reusable(examples, earlier)
    # Saved results that this run does not look at (--limit, a shortened dataset)
    # stay in the file: they were paid for and a later --resume can use them. Only
    # the result of an example whose input changed is dropped; it is run again.
    ids = {example.id for example in examples}
    kept = tuple(
        result for id_, result in earlier.items() if id_ in completed or id_ not in ids
    )
    show_progress = sys.stderr.isatty() if args.progress is None else args.progress
    finished = len(completed)
    if judge is not None:
        _announce(_plan(judge, examples, completed), judge)
    if args.resume and show_progress:
        print(
            f"resuming: {finished} of {len(examples)} examples already done", file=sys.stderr
        )

    try:
        with PartialWriter(results_path, _settings(args, model), kept) as writer:

            def on_complete(result: ExampleResult) -> None:
                nonlocal finished
                writer.write(result)
                finished += 1
                if show_progress:
                    status = "error" if result.error is not None else "ok"
                    if result.truncated:
                        status += ", truncated"
                    print(
                        f"[{finished}/{len(examples)}] {result.id}: {status} "
                        f"({result.latency_seconds:.1f} s)",
                        file=sys.stderr,
                    )

            try:
                run = run_eval(
                    examples,
                    model,
                    metrics,
                    concurrency=args.concurrency,
                    dataset_name=args.dataset.as_posix(),
                    on_complete=on_complete,
                    seed=args.seed,
                    group_by=args.group_by,
                    completed=completed,
                )
            except KeyboardInterrupt:
                print(
                    f"interrupted: {finished} of {len(examples)} results are saved in "
                    f"{results_path.as_posix()}; run the same command with --resume to continue",
                    file=sys.stderr,
                )
                return EXIT_INTERRUPTED
    except OSError as exc:
        print(f"error: cannot write {results_path.as_posix()} ({exc})", file=sys.stderr)
        return EXIT_BAD_INPUT
    return _finish(run, args.out_dir, thresholds, command="run", as_json=args.json)


def _rescore(args: argparse.Namespace) -> int:
    if not _set_regex_timeout(args.regex_timeout):
        return EXIT_BAD_INPUT
    out_dir = args.out_dir if args.out_dir is not None else args.report.parent / "rescored"
    try:
        names = (
            _metric_names(args.metrics)
            if args.metrics is not None
            else list(read_report(args.report)["metrics"])
        )
        judge = _build_judge(args, names)
        metrics: dict[str, Metric] = resolve_metrics(names, judge)
        thresholds = parse_thresholds(args.fail_under, list(metrics))
        same_folder = (out_dir / "report.json").resolve() == args.report.resolve()
        if same_folder and not (judge is not None and args.judge_dry_run):
            raise OutputError(
                "--out-dir is the folder of the report being rescored; "
                "choose another folder so the original is kept"
            )
        to_score = [
            result for result in load_run(args.report)[1] if not generation_failed(result)
        ]
        validate_examples(
            [Example(result.id, result.input, result.expected) for result in to_score],
            list(metrics),
            args.report.name,
        )
        if judge is not None:
            plan = judge.plan([
                (result.input, result.output, result.expected) for result in to_score
            ])
            if args.judge_dry_run:
                return _dry_run(plan, judge, "rescore", args.json)
        check_output_dir(out_dir)
        if judge is not None:
            _announce(plan, judge)
        run = rescore_report(args.report, metrics, seed=args.seed, group_by=args.group_by)
    except (DatasetError, ReportError, MetricError, ThresholdError, OutputError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    return _finish(run, out_dir, thresholds, command="rescore", as_json=args.json)


def _compare(args: argparse.Namespace) -> int:
    try:
        comparison = compare_reports(load_report(args.old), load_report(args.new))
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.json:
        _print_json(comparison.to_dict())
    else:
        print(render_comparison(comparison))
    return EXIT_OK


def _calibrate(args: argparse.Namespace) -> int:
    try:
        name, items = load_calibration(args.dataset)
        judge = _build_judge(args, [JUDGE_METRIC])
    except (DatasetError, MetricError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    assert judge is not None
    plan = judge.plan([(item.input, item.answer, item.expected) for item in items])
    if args.judge_dry_run:
        return _dry_run(plan, judge, "calibrate", args.json)
    _announce(plan, judge)
    result = calibrate(items, judge, dataset=name)
    if args.json:
        _print_json({**result.to_dict(), "exit_code": int(bool(result.errors))})
    else:
        print(render_calibration(result))
    return EXIT_EXAMPLE_ERRORS if result.errors else EXIT_OK


def _metrics(args: argparse.Namespace) -> int:
    if args.json:
        _print_json({
            "schema_version": SCHEMA_VERSION,
            "command": "metrics",
            "metrics": [
                {"name": name, "needs_judge": name == JUDGE_METRIC} for name in METRICS
            ],
        })
    else:
        print("\n".join(METRICS))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``evalbench`` console script. Returns the exit code.

    Exit codes: 0 for a clean run, 1 if any example errored (a partial
    result), 2 for bad usage or bad input, 3 if a ``--fail-under`` threshold
    was missed (whether or not examples errored), 130 if a run was
    interrupted. ``compare`` returns 0 or 2, ``calibrate`` 0, 1 or 2.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "metrics":
        return _metrics(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "rescore":
        return _rescore(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
