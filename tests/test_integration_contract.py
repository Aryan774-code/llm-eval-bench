"""The machine contract in docs/integration.md, checked against what the commands really print."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import evalbench
from evalbench import cli, evaluate
from evalbench.cli import main
from evalbench.dataset import DatasetError, load_jsonl
from evalbench.judge import JudgeReply
from evalbench.metrics import MetricError
from evalbench.models import EchoModel, ModelError
from evalbench.runner import SCHEMA_VERSION, RunResult

ROOT = Path(__file__).resolve().parent.parent
DOCUMENT = (ROOT / "docs" / "integration.md").read_text(encoding="utf-8")

# Objects whose keys are data (metric names, group names, dataset fields), not part of the shape.
FREE_KEYS = {
    "aggregate", "scores", "groups", "intervals", "metadata", "whole_reports",
}


def documented(name: str) -> Any:
    """The JSON example that docs/integration.md shows under ``<!-- example: name -->``."""
    match = re.search(
        rf"<!-- example: {re.escape(name)} -->\n```json\n(.*?)\n```", DOCUMENT, re.DOTALL
    )
    assert match, f"docs/integration.md has no example '{name}'"
    return json.loads(match[1])


def kind(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return {str: "string", list: "list", dict: "object", type(None): "null"}[type(value)]


def differences(shown: Any, real: Any, where: str = "$", parent: str = "") -> list[str]:
    """Where the shape of ``real`` output departs from the ``shown`` example.

    Objects must have the same keys, except the ones whose keys are data.
    Values must be of the same kind; ``null`` on either side fits anything,
    since the document says which values may be null. Every item of a list
    must fit the first item shown.
    """
    if shown is None or real is None:
        return []
    if kind(shown) != kind(real):
        return [f"{where}: documented as {kind(shown)}, is {kind(real)}"]
    found: list[str] = []
    if isinstance(shown, dict):
        if parent in FREE_KEYS:
            pattern = next(iter(shown.values()), None)
            for key, value in real.items():
                found += differences(pattern, value, f"{where}.{key}", "")
            return found
        if set(shown) != set(real):
            missing = sorted(set(shown) - set(real))
            extra = sorted(set(real) - set(shown))
            found.append(f"{where}: keys differ, not printed {missing}, not documented {extra}")
        for key in set(shown) & set(real):
            found += differences(shown[key], real[key], f"{where}.{key}", key)
    elif isinstance(shown, list) and shown:
        for index, item in enumerate(real):
            found += differences(shown[0], item, f"{where}[{index}]", parent)
    return found


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run_json(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, Any, str]:
    capsys.readouterr()
    code = main(list(arguments))
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out else None, captured.err


RUN = [
    "run", "--dataset", "examples/qa_sample.jsonl", "--model", "rule:examples/rules.json",
    "--limit", "2", "--group-by", "topic", "--fail-under", "exact_match=0.4",
    "--out-dir", "reports/new", "--json",
]


def test_the_shape_checker_notices_differences():
    shown = {"a": 1, "b": [{"c": "x"}], "aggregate": {"m": 1.0}, "n": None}
    assert differences(shown, {"a": 2, "b": [], "aggregate": {"other": 0.5}, "n": {"x": 1}}) == []
    assert differences(shown, {"a": "2", "b": [], "aggregate": {}, "n": None})
    assert differences(shown, {"a": 2, "b": [{"d": "x"}], "aggregate": {}, "n": None})
    assert differences(shown, {"a": 2, "b": [], "aggregate": {"m": "high"}, "n": None})
    assert differences(shown, {"a": 2, "b": [], "aggregate": {}})
    assert differences(shown, {"a": 2, "b": [], "aggregate": {}, "n": None, "new": 1})


def test_run_json_prints_the_documented_shape(workdir: Path, capsys: pytest.CaptureFixture[str]):
    code, printed, err = run_json(capsys, *RUN)
    shown = documented("run")
    assert code == 0 and printed["exit_code"] == 0
    assert differences(shown, printed) == []
    assert printed["schema_version"] == SCHEMA_VERSION == shown["schema_version"] == 1
    # Apart from the clock, the documented example is exactly what the command prints.
    for data in (shown, printed):
        del data["started_at"], data["duration_seconds"]
        for result in data["results"]:
            del result["latency_seconds"]
    assert printed == shown
    assert "Wrote" not in err  # the summary is not printed anywhere in JSON mode


def test_report_json_is_the_same_object_without_the_four_command_keys(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    _, printed, _ = run_json(capsys, *RUN)
    report = json.loads(Path(printed["report_files"]["json"]).read_text(encoding="utf-8"))
    extra = {"command", "exit_code", "report_files", "thresholds"}
    assert set(printed) - set(report) == extra
    assert report == {key: value for key, value in printed.items() if key not in extra}
    assert Path(printed["report_files"]["markdown"]).is_file()


def test_every_key_that_is_printed_is_in_a_table_of_the_document(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    _, printed, _ = run_json(capsys, *RUN)
    run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo",
        "--out-dir", "reports/old", "--json",
    )
    _, compared, _ = run_json(
        capsys, "compare", "reports/old/report.json", "reports/new/report.json", "--json"
    )
    for data in (printed, printed["results"][0], compared):
        for key in data:
            assert re.search(rf"^\| [^|]*`{key}`", DOCUMENT, re.MULTILINE), key


def test_rescore_json_has_the_shape_of_run_json(workdir: Path, capsys: pytest.CaptureFixture[str]):
    run_json(capsys, *RUN)
    code, printed, _ = run_json(
        capsys, "rescore", "reports/new/report.json", "--metrics", "contains", "--json"
    )
    assert code == 0
    assert differences(documented("run"), printed) == []
    assert printed["command"] == "rescore"
    assert printed["rescored_from"] == evalbench.__version__
    assert printed["report_files"]["json"] == "reports/new/rescored/report.json"


def test_compare_json_prints_the_documented_shape(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    run_json(capsys, *RUN)
    run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo", "--limit", "2",
        "--out-dir", "reports/old", "--json",
    )
    code, printed, _ = run_json(
        capsys, "compare", "reports/old/report.json", "reports/new/report.json", "--json"
    )
    assert code == 0
    assert differences(documented("compare"), printed) == []
    assert printed == documented("compare")


def test_metrics_json_is_exactly_what_the_document_shows(capsys: pytest.CaptureFixture[str]):
    code, printed, _ = run_json(capsys, "metrics", "--json")
    assert code == 0
    assert printed == documented("metrics")


class StubBackend:
    def complete(self, system: str, user: str) -> JudgeReply:
        return JudgeReply('{"reasoning": "fine", "score": 4}', 11, 7)


@pytest.fixture
def stub_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "AnthropicJudgeBackend", lambda *args, **options: StubBackend())


def test_the_judge_objects_have_the_documented_shape(
    workdir: Path, stub_judge: None, capsys: pytest.CaptureFixture[str]
):
    code, printed, _ = run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo", "--limit", "2",
        "--metrics", "llm_judge", "--judge-budget", "10", "--out-dir", "reports/judged", "--json",
    )
    assert code == 0
    shown = documented("judged")
    assert differences(shown["judge"], printed["judge"]) == []
    assert differences(shown["results"][0]["judge"], printed["results"][0]["judge"]) == []
    assert differences(documented("run"), printed) == []


def test_the_dry_run_and_calibrate_have_the_documented_shape(
    workdir: Path, stub_judge: None, capsys: pytest.CaptureFixture[str]
):
    code, printed, _ = run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo", "--limit", "2",
        "--metrics", "llm_judge", "--judge-budget", "10", "--judge-dry-run", "--json",
        "--judge-model", "claude-opus-5-6",
    )
    assert code == 0
    assert printed == documented("dry-run")
    for command in (
        ["rescore", "reports/r/report.json", "--metrics", "llm_judge"],
        ["calibrate"],
    ):
        if command[0] == "rescore":
            run_json(
                capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo",
                "--out-dir", "reports/r", "--json",
            )
        code, printed, _ = run_json(capsys, *command, "--judge-dry-run", "--json")
        assert code == 0 and printed["command"] == command[0]
        assert differences(documented("dry-run"), printed) == []
    code, printed, _ = run_json(capsys, "calibrate", "--json")
    assert code == 0
    assert differences(documented("calibrate"), printed) == []


# --- exit codes --------------------------------------------------------------------------


def test_exit_code_1_is_a_partial_result_with_complete_json(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    """Some examples fail, the others are scored, and the JSON is whole."""
    Path("tool.py").write_text(
        "import sys\n"
        "if 'Japan' in sys.argv[1]:\n"
        "    sys.exit('no answer for this one')\n"
        "print('Paris')\n",
        encoding="utf-8",
    )
    Path("tool.json").write_text(
        json.dumps({"argv": [sys.executable, "tool.py", "{input}"]}), encoding="utf-8"
    )
    code, printed, _ = run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "command:tool.json",
        "--limit", "2", "--out-dir", "out", "--json",
    )
    assert code == 1 and printed["exit_code"] == 1
    assert (printed["examples"], printed["errors"]) == (2, 1)
    good, bad = printed["results"]
    assert good["error"] is None and good["scores"]["exact_match"] == 1.0
    assert bad["scores"] == {} and bad["output"] == ""
    assert bad["error"].startswith("ModelError: ") and "exited with code 1" in bad["error"]
    assert bad["error"].endswith("no answer for this one")
    assert printed["aggregate"]["exact_match"] == 0.5  # the failure counts as 0
    assert differences(documented("run"), printed) == []


def test_exit_code_3_is_a_missed_threshold_with_complete_json(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    code, printed, _ = run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo",
        "--fail-under", "exact_match=0.9", "--fail-under", "token_f1=0", "--out-dir", "out",
        "--json",
    )
    assert code == 3 and printed["exit_code"] == 3
    assert [(item["metric"], item["passed"]) for item in printed["thresholds"]] == [
        ("exact_match", False), ("token_f1", True),
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "--dataset", "no-such-file.jsonl", "--model", "echo", "--json"],
        ["run", "--dataset", "examples/qa_sample.jsonl", "--model", "nonsense", "--json"],
        ["run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo", "--metrics", "x",
         "--json"],
        ["run", "--dataset", "examples/qa_sample.jsonl", "--model", "echo", "--limit", "0",
         "--json"],
        ["rescore", "no-such-report.json", "--json"],
        ["compare", "a.json", "b.json", "--json"],
        ["calibrate", "--dataset", "no-such-set.jsonl", "--json"],
    ],
)
def test_exit_code_2_is_an_input_error_with_nothing_on_stdout(
    workdir: Path, capsys: pytest.CaptureFixture[str], arguments: list[str]
):
    code, printed, err = run_json(capsys, *arguments)
    assert code == 2
    assert printed is None
    assert err.startswith("error: ") and len(err.splitlines()) == 1


@pytest.mark.parametrize(
    "arguments",
    [["run", "--json"], ["run", "--no-such-option"], ["frobnicate"], [], ["metrics", "extra"]],
)
def test_exit_code_2_is_bad_usage(capsys: pytest.CaptureFixture[str], arguments: list[str]):
    with pytest.raises(SystemExit) as stopped:
        main(arguments)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("usage: ")


def test_the_exit_code_table_of_the_document_matches_the_program():
    table = DOCUMENT.split("## Exit codes", 1)[1].split("\n## ", 1)[0]
    documented_codes = {int(code) for code in re.findall(r"^\| `(\d+)` \|", table, re.MULTILINE)}
    program = {getattr(cli, name) for name in dir(cli) if name.startswith("EXIT_")}
    assert documented_codes == program == {0, 1, 2, 3, 130}
    assert "partial result" in table and "bad usage or input error" in table


def test_as_a_real_process_stdout_is_only_json_and_messages_go_to_stderr(workdir: Path):
    """The streams of a real process, not captured ones: this is what a caller sees."""
    finished = subprocess.run(
        [
            sys.executable, "-m", "evalbench", "run", "--dataset", "examples/qa_sample.jsonl",
            "--model", "echo", "--progress", "--fail-under", "exact_match=0.5",
            "--out-dir", "out", "--json",
        ],
        capture_output=True, check=False, cwd=workdir, stdin=subprocess.DEVNULL,
    )
    assert finished.returncode == 3
    stdout = finished.stdout.decode("ascii")  # ASCII, as documented
    printed = json.loads(stdout)
    assert printed["exit_code"] == 3 and printed["schema_version"] == 1
    assert stdout.startswith("{") and stdout.rstrip("\r\n").endswith("}")
    stderr = finished.stderr.decode("utf-8")
    assert "[8/8]" in stderr  # progress went to stderr

    failed = subprocess.run(
        [sys.executable, "-m", "evalbench", "run", "--dataset", "missing.jsonl", "--model",
         "echo", "--json"],
        capture_output=True, check=False, cwd=workdir, stdin=subprocess.DEVNULL,
    )
    assert failed.returncode == 2 and failed.stdout == b""
    assert failed.stderr.decode("utf-8").startswith("error: dataset not found")


def test_json_output_is_ascii_whatever_the_dataset_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text(
        json.dumps({"id": "ü", "input": "日本語 🙂 \ud83d", "expected": "x"}) + "\n", encoding="utf-8"
    )
    capsys.readouterr()
    assert main([
        "run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(tmp_path / "o"),
        "--json",
    ]) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert json.loads(out)["results"][0]["input"] == "日本語 🙂 \ud83d"


# --- the Python entry point ------------------------------------------------------------------


def test_the_python_example_of_the_document_runs(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    (block,) = re.findall(r"^```python\n(.*?)^```", DOCUMENT, re.MULTILINE | re.DOTALL)
    scope: dict[str, Any] = {"__name__": "integration"}
    exec(compile(block, "docs/integration.md", "exec"), scope)  # noqa: S102
    assert capsys.readouterr().out.strip() == "0.375"
    report = scope["report"]
    assert report["schema_version"] == evalbench.SCHEMA_VERSION == 1
    written = json.loads(Path("reports/from-python/report.json").read_text(encoding="utf-8"))
    assert written == report


def test_evaluate_gives_what_the_command_line_gives(
    workdir: Path, capsys: pytest.CaptureFixture[str]
):
    _, printed, _ = run_json(
        capsys, "run", "--dataset", "examples/qa_sample.jsonl", "--model",
        "rule:examples/rules.json", "--metrics", "exact_match,rouge_l", "--group-by", "topic",
        "--out-dir", "cli", "--json",
    )
    run = evaluate(
        Path("examples/qa_sample.jsonl"), "rule:examples/rules.json",
        metrics=["exact_match", "rouge_l"], group_by="topic",
    )
    assert isinstance(run, RunResult)
    data = run.to_dict()
    for key in ("aggregate", "confidence_intervals", "groups", "examples", "errors", "model",
                "dataset", "metrics"):
        assert data[key] == printed[key], key
    assert [r["scores"] for r in data["results"]] == [r["scores"] for r in printed["results"]]
    assert not Path("reports").exists()  # nothing is written unless out_dir is given


def test_evaluate_takes_loaded_examples_a_model_object_and_a_limit(workdir: Path):
    examples = load_jsonl(Path("examples/qa_sample.jsonl"))
    run = evaluate(examples, EchoModel(), ["token_f1"], limit=3, concurrency=1, seed=7)
    assert run.total == 3 and run.model == "echo" and run.dataset == "examples"
    assert run.bootstrap is not None and run.bootstrap.seed == 7
    assert evaluate(examples, EchoModel()).metrics == ("exact_match", "token_f1")


def test_evaluate_raises_where_the_command_line_exits_with_2(workdir: Path):
    with pytest.raises(FileNotFoundError):
        evaluate("missing.jsonl", "echo")
    with pytest.raises(MetricError, match="unknown metric"):
        evaluate("examples/qa_sample.jsonl", "echo", ["nope"])
    with pytest.raises(MetricError, match="needs a judge"):
        evaluate("examples/qa_sample.jsonl", "echo", ["llm_judge"])
    with pytest.raises(ModelError, match="unknown model"):
        evaluate("examples/qa_sample.jsonl", "nonsense")
    Path("bad.jsonl").write_text('{"input": "x"}\n', encoding="utf-8")
    with pytest.raises(DatasetError):
        evaluate("bad.jsonl", "echo")
    Path("pattern.jsonl").write_text('{"input": "x", "expected": "(a+)+$"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="unsafe regular expression"):
        evaluate("pattern.jsonl", "echo", ["regex_match"])


def test_the_package_exports_only_what_it_documents():
    assert evalbench.__all__ == ["SCHEMA_VERSION", "__version__", "evaluate"]
    assert evalbench.evaluate is evaluate
    with pytest.raises(AttributeError):
        evalbench.no_such_name  # noqa: B018
