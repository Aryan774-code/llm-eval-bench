from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalbench.cli import main
from evalbench.dataset import Example
from evalbench.metrics import resolve_metrics
from evalbench.models import EchoModel
from evalbench.report import render_markdown, table_cell, write_reports
from evalbench.runner import run_eval

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
DATASET = EXAMPLES_DIR / "qa_sample.jsonl"
RULES = EXAMPLES_DIR / "rules.json"


class FailingModel:
    name = "failing"

    def generate(self, prompt: str) -> str:
        raise RuntimeError("nope")


def small_run():
    examples = [
        Example(id="a", input="hello | world", expected=("hello | world",)),
        Example(id="b", input="line one\nline two", expected=("other", "another")),
    ]
    return run_eval(examples, EchoModel(), resolve_metrics(["exact_match"]), dataset_name="d.jsonl")


# --- report -----------------------------------------------------------------


def test_markdown_report_contains_summary_and_rows():
    text = render_markdown(small_run())
    assert "# Evaluation report" in text
    assert "- Model: `echo`" in text
    assert "| exact_match | 0.500 |" in text
    assert "| ID | Input | Expected | Output | exact_match |" in text


def test_markdown_cells_escape_pipes_and_flatten_newlines():
    text = render_markdown(small_run())
    assert "hello \\| world" in text
    assert "| b | line one line two | other / another | line one line two | 0.000 |" in text


def test_markdown_truncates_long_cells():
    examples = [Example(id="long", input="word " * 100, expected=("x",))]
    text = render_markdown(run_eval(examples, EchoModel(), resolve_metrics(["exact_match"])))
    row = next(line for line in text.splitlines() if line.startswith("| long |"))
    assert "..." in row
    assert len(row) < 300


def test_markdown_shows_errors_instead_of_scores():
    examples = [Example(id="a", input="x", expected=("x",))]
    text = render_markdown(run_eval(examples, FailingModel(), resolve_metrics(["exact_match"])))
    assert "- Errors: 1" in text
    assert "| a | x | x | ERROR: RuntimeError: nope | - |" in text


def test_write_reports_creates_both_files(tmp_path: Path):
    run = small_run()
    json_path, markdown_path = write_reports(run, tmp_path / "nested" / "out")
    assert json.loads(json_path.read_text(encoding="utf-8")) == run.to_dict()
    assert markdown_path.read_text(encoding="utf-8") == render_markdown(run)


# --- CLI --------------------------------------------------------------------


def test_cli_run_on_the_sample_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = main([
        "run",
        "--dataset", str(DATASET),
        "--model", f"rule:{RULES}",
        "--metrics", "exact_match,token_f1,rouge_l,contains",
        "--out-dir", str(tmp_path),
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "Examples: 8 (0 errors)" in out
    assert "exact_match  0.375" in out
    assert "contains     0.625" in out

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["examples"] == 8
    assert report["aggregate"]["exact_match"] == 0.375
    assert [result["id"] for result in report["results"]][:2] == ["capital-france", "capital-japan"]
    assert (tmp_path / "report.md").is_file()


def test_cli_limit_and_echo_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = main([
        "run", "--dataset", str(DATASET), "--model", "echo", "--limit", "3",
        "--out-dir", str(tmp_path),
    ])
    assert code == 0
    assert "Examples: 3 (0 errors)" in capsys.readouterr().out


def test_cli_exits_with_one_when_an_example_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text(json.dumps({"input": "x", "expected": "x"}) + "\n", encoding="utf-8")
    # The response refers to a group the pattern does not have, so the example errors.
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps({"rules": [{"pattern": "x", "response": "\\1"}]}), encoding="utf-8"
    )
    code = main([
        "run", "--dataset", str(dataset), "--model", f"rule:{rules}", "--metrics", "regex_match",
        "--out-dir", str(tmp_path / "out"),
    ])
    assert code == 1
    assert "Examples: 1 (1 errors)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--metrics", "bleu"], "unknown metric 'bleu'"),
        (["--model", "nonsense"], "unknown model 'nonsense'"),
        (["--concurrency", "0"], "--concurrency must be a positive integer"),
        (["--limit", "0"], "--limit must be a positive integer"),
    ],
)
def test_cli_rejects_bad_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
):
    args = ["run", "--dataset", str(DATASET), "--model", "echo", "--out-dir", str(tmp_path)]
    assert main(args + extra) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


def test_cli_reports_missing_dataset(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = main(["run", "--dataset", str(tmp_path / "missing.jsonl"), "--model", "echo"])
    assert code == 2
    assert "dataset not found" in capsys.readouterr().err


def test_cli_anthropic_without_key_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = main([
        "run", "--dataset", str(DATASET), "--model", "anthropic", "--out-dir", str(tmp_path),
    ])
    assert code == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_cli_lists_metrics(capsys: pytest.CaptureFixture[str]):
    assert main(["metrics"]) == 0
    assert capsys.readouterr().out.split() == [
        "exact_match", "token_f1", "rouge_l", "regex_match", "contains", "llm_judge",
    ]


# --- awkward input and output -----------------------------------------------


def test_markdown_cells_keep_a_backslash_before_a_pipe_inside_the_cell():
    # Two backslashes are a literal one, and the third escapes the pipe.
    assert table_cell(r"a\|b") == r"a\\\|b"
    assert table_cell(r"\d+") == r"\d+"


def test_markdown_shows_confidence_intervals():
    text = render_markdown(small_run())
    assert "| Metric | Mean score | 95% CI |" in text
    assert "| exact_match | 0.500 | [0.000, 1.000] |" in text
    assert "1000 resamples, seed 0" in text


def test_single_example_has_no_confidence_interval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    main([
        "run", "--dataset", str(DATASET), "--model", "echo", "--limit", "1",
        "--out-dir", str(tmp_path),
    ])
    assert "exact_match  0.000  n/a" in capsys.readouterr().out
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| exact_match | 0.000 | n/a |" in markdown
    assert "needs at least two examples" in markdown


def test_cli_seed_is_recorded(tmp_path: Path):
    main([
        "run", "--dataset", str(DATASET), "--model", f"rule:{RULES}", "--seed", "7",
        "--out-dir", str(tmp_path),
    ])
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["confidence_intervals"]["seed"] == 7
    assert set(report["confidence_intervals"]["intervals"]["token_f1"]) == {"low", "high"}


def test_cli_writes_reports_for_a_lone_surrogate(tmp_path: Path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"input": "\\ud83d", "expected": "x"}\n', encoding="utf-8")
    assert main(["run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["results"][0]["output"] == "\ud83d"


def test_cli_rejects_unreadable_datasets(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    latin = tmp_path / "latin.jsonl"
    latin.write_bytes(b'{"input": "caf\xe9", "expected": "x"}\n')
    assert main(["run", "--dataset", str(latin), "--model", "echo"]) == 2
    assert "not valid UTF-8" in capsys.readouterr().err
    assert main(["run", "--dataset", str(tmp_path), "--model", "echo"]) == 2
    assert "cannot read dataset" in capsys.readouterr().err


def test_cli_checks_the_output_folder_before_calling_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the model must not run")

    monkeypatch.setattr("evalbench.cli.run_eval", fail)
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    code = main(["run", "--dataset", str(DATASET), "--model", "echo", "--out-dir", str(blocker)])
    assert code == 2
    assert "cannot create --out-dir" in capsys.readouterr().err
