"""Tests for the time limit on ``regex_match`` and for the round 3 resume fixes.

The slow pattern used here, ``(a|aa)+$``, passes the pattern guard: on a run of
"a" followed by another letter it tries a Fibonacci number of ways to split the
run, which for 60 letters is far beyond any test's patience.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from evalbench import metrics, regex_worker
from evalbench.cli import main
from evalbench.dataset import Example
from evalbench.metrics import MetricError, regex_match, resolve_metrics
from evalbench.runner import run_eval

SLOW_PATTERN = "(a|aa)+$"
SLOW_TEXT = "a" * 60 + "b"


@pytest.fixture(autouse=True)
def default_timeout():
    yield
    metrics.set_regex_timeout(metrics.DEFAULT_REGEX_TIMEOUT)


def write_dataset(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8", newline="\n"
    )
    return path


def test_a_runaway_pattern_is_stopped_at_the_time_limit():
    metrics.set_regex_timeout(0.5)
    started = time.perf_counter()
    with pytest.raises(MetricError, match="gave up after 0.5 s"):
        regex_match(SLOW_TEXT, SLOW_PATTERN)
    assert time.perf_counter() - started < 20
    # The helper that was killed is replaced, and ordinary patterns still work.
    assert regex_match("The answer is 42.", r"\b42\b") == 1.0
    assert regex_match("The answer is 420.", r"\b42\b") == 0.0


def test_the_default_limit_is_two_seconds():
    assert metrics.DEFAULT_REGEX_TIMEOUT == 2.0
    assert metrics.get_regex_timeout() == 2.0


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_the_limit_must_be_a_sensible_number(bad: float):
    with pytest.raises(ValueError, match="regex timeout"):
        metrics.set_regex_timeout(bad)


@pytest.mark.parametrize("off", [0, None])
def test_zero_switches_the_limit_off_and_matches_in_process(
    off: float | None, monkeypatch: pytest.MonkeyPatch
):
    def no_helper(*args: object) -> bool:
        raise AssertionError("the helper process must not be used")

    monkeypatch.setattr(regex_worker, "search", no_helper)
    metrics.set_regex_timeout(off)
    assert metrics.get_regex_timeout() is None
    assert regex_match("PARIS", "paris") == 1.0


@pytest.mark.parametrize(
    ("text", "pattern"),
    [
        ("line one\nline two", r"one.line"),  # DOTALL: the dot matches a newline
        ("line one\r\nline two", r"one\r\nline"),
        ("line one\r\nline two", r"^line two$"),  # not MULTILINE: no match
        ("caf\u00e9 CAF\u00c9", "caf\u00e9 caf\u00e9"),  # IGNORECASE on non-ASCII
        ("\u6771\u4eac", "^\u6771\u4eac$"),
        ("tab\there", r"tab\there"),
        ("nul\x00byte", "nul\x00byte"),
        ("emoji \U0001f600", "\U0001f600$"),
        ("lone \ud83d surrogate", "\ud83d"),
        ("", "^$"),
        ("", "a"),
        ('quote " and \\ backslash', r'" and \\ back'),
        ("x" * 200_000 + "end", "end$"),
    ],
)
def test_the_helper_gives_the_same_answer_as_re(text: str, pattern: str):
    expected = 1.0 if re.search(pattern, text, re.IGNORECASE | re.DOTALL) else 0.0
    assert regex_match(text, pattern) == expected


def test_searches_from_several_threads_do_not_mix_up_their_answers():
    wrong: list[tuple[int, int]] = []

    def work(thread: int) -> None:
        for number in range(40):
            text = f"thread {thread} item {number}"
            hit = regex_match(text, rf"^thread {thread} item {number}$")
            miss = regex_match(text, rf"^thread {thread + 1} item {number}$")
            if (hit, miss) != (1.0, 0.0):
                wrong.append((thread, number))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []


def test_a_helper_that_died_is_replaced():
    assert regex_match("abc", "b") == 1.0
    for helper in regex_worker._idle:
        helper._process.kill()
        helper._process.wait()
    assert regex_match("abc", "b") == 1.0
    assert regex_match("abc", "z") == 0.0


def test_shutdown_stops_the_helpers_and_they_come_back():
    assert regex_match("abc", "b") == 1.0
    processes = [helper._process for helper in regex_worker._idle]
    assert processes
    regex_worker.shutdown()
    assert regex_worker._idle == []
    assert all(process.poll() is not None for process in processes)
    assert regex_match("abc", "c$") == 1.0


def test_a_helper_that_cannot_start_is_a_metric_error(monkeypatch: pytest.MonkeyPatch):
    regex_worker.shutdown()
    monkeypatch.setattr(regex_worker.sys, "executable", "")
    with pytest.raises(MetricError, match="--regex-timeout 0"):
        regex_match("abc", "b")


class FixedModel:
    name = "fixed"

    def __init__(self, outputs: dict[str, str]) -> None:
        self.outputs = outputs
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.outputs[prompt]


def test_a_timeout_is_recorded_as_an_error_of_that_example_only():
    metrics.set_regex_timeout(0.5)
    examples = [
        Example(id="fast", input="1", expected=("^yes$",)),
        Example(id="slow", input="2", expected=(SLOW_PATTERN,)),
        Example(id="last", input="3", expected=("^no$",)),
    ]
    model = FixedModel({"1": "yes", "2": SLOW_TEXT, "3": "yes"})
    run = run_eval(examples, model, resolve_metrics(["regex_match"]), concurrency=3)
    fast, slow, last = run.results
    assert (fast.scores, fast.error) == ({"regex_match": 1.0}, None)
    assert (last.scores, last.error) == ({"regex_match": 0.0}, None)
    assert slow.scores == {}
    assert slow.error is not None
    assert slow.error.startswith("MetricError: regex_match gave up after 0.5 s")
    assert slow.output == SLOW_TEXT  # the output is kept, so it can be scored again
    assert run.errors == 1
    assert run.aggregate["regex_match"] == pytest.approx(1 / 3)


def slow_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], FixedModel]:
    dataset = write_dataset(
        tmp_path / "d.jsonl",
        {"id": "fast", "input": "1", "expected": "^yes$"},
        {"id": "slow", "input": "2", "expected": SLOW_PATTERN},
    )
    model = FixedModel({"1": "yes", "2": SLOW_TEXT})
    monkeypatch.setattr("evalbench.cli.build_model", lambda *args, **kwargs: model)
    args = [
        "run", "--dataset", str(dataset), "--model", "x", "--metrics", "regex_match",
        "--out-dir", str(tmp_path / "o"), "--no-progress", "--regex-timeout", "0.5",
    ]
    return args, model


def test_cli_run_reports_a_timeout_and_exits_with_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args, _ = slow_run(tmp_path, monkeypatch)
    assert main(args) == 1
    assert "Examples: 2 (1 errors)" in capsys.readouterr().out
    report = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    slow = report["results"][1]
    assert slow["error"].startswith("MetricError: regex_match gave up after 0.5 s")
    assert slow["output"] == SLOW_TEXT
    assert "ERROR: MetricError: regex_match gave up" in (tmp_path / "o" / "report.md").read_text(
        encoding="utf-8"
    )


def test_resume_scores_a_saved_output_again_instead_of_calling_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An example whose *scoring* failed has its output on disk. Resuming must
    not pay for that output a second time."""
    args, model = slow_run(tmp_path, monkeypatch)
    assert main(args) == 1
    assert sorted(model.prompts) == ["1", "2"]
    model.prompts.clear()
    assert main([*args, "--resume"]) == 1
    assert model.prompts == []
    report = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert report["resumed"] == 2
    assert report["results"][1]["error"].startswith("MetricError: regex_match gave up")


def test_rescore_tries_a_timed_out_example_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    args, _ = slow_run(tmp_path, monkeypatch)
    assert main(args) == 1
    capsys.readouterr()
    report = str(tmp_path / "o" / "report.json")
    assert main(["rescore", report, "--metrics", "contains", "--regex-timeout", "0.5"]) == 0
    assert "Examples: 2 (0 errors)" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "abc"])
def test_cli_rejects_a_bad_regex_timeout(
    value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = write_dataset(tmp_path / "d.jsonl", {"input": "a", "expected": "a"})
    args = ["run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(tmp_path / "o")]
    try:
        code = main([*args, "--regex-timeout", value])
    except SystemExit as exc:  # argparse refuses text that is not a number
        code = exc.code
    assert code == 2
    assert "regex-timeout" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_cli_regex_timeout_zero_runs_without_a_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def no_helper(*args: object) -> bool:
        raise AssertionError("the helper process must not be used")

    monkeypatch.setattr(regex_worker, "search", no_helper)
    dataset = write_dataset(tmp_path / "d.jsonl", {"input": "abc", "expected": "^abc$"})
    args = [
        "run", "--dataset", str(dataset), "--model", "echo", "--metrics", "regex_match",
        "--out-dir", str(tmp_path / "o"), "--regex-timeout", "0",
    ]
    assert main(args) == 0


# --- --resume keeps saved results that this run does not look at -------------


def test_resume_with_a_limit_keeps_the_other_saved_results(tmp_path: Path):
    """``--resume --limit 2`` used to rewrite results.jsonl with two results and
    drop the rest, so the next full ``--resume`` paid for them again."""
    dataset = write_dataset(
        tmp_path / "d.jsonl",
        *({"id": f"q{n}", "input": f"in{n}", "expected": f"in{n}"} for n in range(5)),
    )
    out = tmp_path / "o"
    args = [
        "run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(out),
        "--no-progress",
    ]
    assert main(args) == 0
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 6

    assert main([*args, "--resume", "--limit", "2"]) == 0
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert sorted(json.loads(line)["id"] for line in lines[1:]) == ["q0", "q1", "q2", "q3", "q4"]
    limited = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (limited["examples"], limited["resumed"]) == (2, 2)

    assert main([*args, "--resume"]) == 0
    full = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (full["examples"], full["resumed"]) == (5, 5)


def test_resume_replaces_the_saved_result_of_an_example_whose_input_changed(tmp_path: Path):
    records = [{"id": f"q{n}", "input": f"in{n}", "expected": f"in{n}"} for n in range(3)]
    dataset = write_dataset(tmp_path / "d.jsonl", *records)
    out = tmp_path / "o"
    args = [
        "run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(out),
        "--no-progress",
    ]
    assert main(args) == 0
    records[1]["input"] = records[1]["expected"] = "changed"
    write_dataset(dataset, *records)
    assert main([*args, "--resume"]) == 0
    rows = [
        json.loads(line)
        for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()[1:]
    ]
    assert sorted((row["id"], row["input"]) for row in rows) == [
        ("q0", "in0"), ("q1", "changed"), ("q2", "in2"),
    ]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (report["examples"], report["resumed"], report["errors"]) == (3, 2, 0)
