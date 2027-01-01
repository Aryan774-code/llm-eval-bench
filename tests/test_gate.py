from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalbench.cli import main
from evalbench.gate import ThresholdError, missed_thresholds, parse_thresholds

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
METRICS = ["exact_match", "token_f1"]


def run_cli(tmp_path: Path, *extra: str) -> int:
    """Run the sample dataset (exact_match 0.375, token_f1 0.607) with extra arguments."""
    return main([
        "run",
        "--dataset", str(EXAMPLES_DIR / "qa_sample.jsonl"),
        "--model", f"rule:{EXAMPLES_DIR / 'rules.json'}",
        "--out-dir", str(tmp_path),
        *extra,
    ])


def run_with_errors(tmp_path: Path, *extra: str) -> int:
    """Three examples: two score 1.0 and one errors, so the mean is 0.667."""
    dataset = tmp_path / "data.jsonl"
    lines = [{"input": text, "expected": "x"} for text in ("x", "x", "boom")]
    dataset.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    # The response refers to a group the pattern does not have, so that example errors.
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps({"default": "x", "rules": [{"pattern": "boom", "response": "\\1"}]}),
        encoding="utf-8",
    )
    return main([
        "run", "--dataset", str(dataset), "--model", f"rule:{rules}", "--metrics", "regex_match",
        "--out-dir", str(tmp_path), *extra,
    ])


def test_parse_thresholds():
    assert parse_thresholds(["exact_match=0.5", " token_f1 = 1 "], METRICS) == {
        "exact_match": 0.5,
        "token_f1": 1.0,
    }
    assert parse_thresholds([], METRICS) == {}


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        (["exact_match"], "must look like metric=value"),
        (["=0.5"], "must look like metric=value"),
        (["bleu=0.5"], "metric 'bleu' is not computed"),
        (["rouge_l=0.5"], "metric 'rouge_l' is not computed"),
        (["exact_match="], "not a number between 0 and 1"),
        (["exact_match=high"], "not a number between 0 and 1"),
        (["exact_match=60"], "not a number between 0 and 1"),
        (["exact_match=-0.1"], "not a number between 0 and 1"),
        (["exact_match=nan"], "not a number between 0 and 1"),
        (["exact_match=0.1", "exact_match=0.9"], "more than once"),
    ],
)
def test_parse_thresholds_rejects(specs: list[str], message: str):
    with pytest.raises(ThresholdError, match=message):
        parse_thresholds(specs, METRICS)


def test_threshold_is_inclusive_and_tolerates_rounding_error():
    just_below = 0.1 + 0.2 + 0.4 - 1e-12
    assert missed_thresholds({"m": just_below}, {"m": 0.7}) == []
    assert missed_thresholds({"m": 0.69999}, {"m": 0.7}) == ["m"]


def test_cli_passes_when_every_threshold_is_met(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert run_cli(tmp_path, "--fail-under", "exact_match=0.375", "--fail-under", "token_f1=0.6") == 0
    assert "pass  exact_match 0.375 (minimum 0.375)" in capsys.readouterr().out


def test_cli_exits_with_three_and_still_writes_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    code = run_cli(tmp_path, "--fail-under", "exact_match=0.3", "--fail-under", "token_f1=0.9")
    out = capsys.readouterr().out
    assert code == 3
    assert "pass  exact_match" in out
    assert "FAIL  token_f1 0.607143 (minimum 0.9)" in out
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "report.md").is_file()


@pytest.mark.parametrize("spec", ["bleu=0.5", "contains=0.5", "exact_match=2"])
def test_cli_rejects_a_bad_threshold_before_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], spec: str
):
    assert run_cli(tmp_path, "--fail-under", spec) == 2
    assert "error: --fail-under" in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


def test_errors_count_against_the_threshold(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # The two examples that worked average 1.0; the errored one still counts.
    assert run_with_errors(tmp_path, "--fail-under", "regex_match=0.9") == 3
    out = capsys.readouterr().out
    assert "FAIL  regex_match 0.666667 (minimum 0.9)" in out
    assert "note: 1 of 3 examples errored; their missing scores count as 0" in out


def test_errors_fail_the_run_even_when_the_threshold_is_met(tmp_path: Path):
    assert run_with_errors(tmp_path, "--fail-under", "regex_match=0.5") == 1
