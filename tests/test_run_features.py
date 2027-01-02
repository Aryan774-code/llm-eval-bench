"""Tests for the 0.2.0 run features: early checks, truncation, usage, resume,
grouping, rescoring and running as a module. Nothing here touches the network."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evalbench import __version__
from evalbench.cli import main
from evalbench.dataset import Example, load_jsonl
from evalbench.metrics import resolve_metrics
from evalbench.models import AnthropicModel, EchoModel, Generation
from evalbench.partial import PartialResultsError, PartialWriter, load_partial, run_settings
from evalbench.report import render_markdown
from evalbench.runner import ExampleResult, group_scores, run_eval, validate_examples

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
DATASET = EXAMPLES_DIR / "qa_sample.jsonl"
RULES = EXAMPLES_DIR / "rules.json"


class CountingModel:
    """Echoes the prompt and records every prompt it was asked."""

    name = "counting"

    def __init__(self, stop_at: int | None = None) -> None:
        self.prompts: list[str] = []
        self.stop_at = stop_at

    def generate(self, prompt: str) -> str:
        if self.stop_at is not None and len(self.prompts) >= self.stop_at:
            raise KeyboardInterrupt
        self.prompts.append(prompt)
        return prompt


def use_model(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    monkeypatch.setattr("evalbench.cli.build_model", lambda *args, **kwargs: model)


def write_dataset(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def numbered(tmp_path: Path, count: int = 5) -> Path:
    return write_dataset(
        tmp_path / "data.jsonl",
        *({"id": f"q{n}", "input": f"in{n}", "expected": f"in{n}"} for n in range(count)),
    )


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- checks before the run --------------------------------------------------


def test_a_folder_named_report_json_stops_the_run_before_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    model = CountingModel()
    use_model(monkeypatch, model)
    out = tmp_path / "out"
    (out / "report.json").mkdir(parents=True)
    assert main(["run", "--dataset", str(DATASET), "--model", "x", "--out-dir", str(out)]) == 2
    assert "report.json: a folder with that name exists" in capsys.readouterr().err
    assert model.prompts == []


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a user who is not root",
)
def test_a_read_only_out_dir_stops_the_run_before_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    model = CountingModel()
    use_model(monkeypatch, model)
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o555)
    try:
        code = main(["run", "--dataset", str(DATASET), "--model", "x", "--out-dir", str(out)])
    finally:
        out.chmod(0o755)
    assert code == 2
    assert "cannot write to --out-dir" in capsys.readouterr().err
    assert model.prompts == []


def test_a_bad_regex_reference_stops_the_run_naming_file_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    model = CountingModel()
    use_model(monkeypatch, model)
    dataset = write_dataset(
        tmp_path / "data.jsonl",
        {"input": "a", "expected": "a"},
        {"input": "b", "expected": ["ok", "(unclosed"]},
    )
    args = ["run", "--dataset", str(dataset), "--model", "x", "--out-dir", str(tmp_path / "o")]
    assert main([*args, "--metrics", "regex_match"]) == 2
    err = capsys.readouterr().err
    assert "data.jsonl:2:" in err
    assert "invalid regular expression" in err
    assert model.prompts == []
    assert not (tmp_path / "o").exists()
    # The same dataset is fine for a metric that does not read patterns.
    assert main([*args, "--metrics", "exact_match"]) == 0


def test_an_unsafe_regex_reference_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = write_dataset(tmp_path / "data.jsonl", {"input": "a", "expected": "(a+)+$"})
    code = main([
        "run", "--dataset", str(dataset), "--model", "echo", "--metrics", "regex_match",
        "--out-dir", str(tmp_path / "o"),
    ])
    assert code == 2
    assert "data.jsonl:1:" in capsys.readouterr().err


def test_validate_examples_without_a_line_number():
    with pytest.raises(ValueError, match="^mine: example 'a': regex_match"):
        validate_examples([Example(id="a", input="x", expected=("(",))], ["regex_match"], "mine")


def test_a_deeply_nested_dataset_line_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "deep.jsonl"
    dataset.write_text("[" * 100_000 + "\n", encoding="utf-8")
    assert main(["run", "--dataset", str(dataset), "--model", "echo"]) == 2
    err = capsys.readouterr().err
    assert "deep.jsonl:1: invalid JSON" in err
    assert "Traceback" not in err


def test_compare_rejects_a_score_too_large_for_a_float(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "big.json"
    huge = "1" + "0" * 400
    row = f'{{"id":"a","input":"x","expected":["y"],"scores":{{"m":{huge}}},"error":null}}'
    path.write_text(f'{{"metrics":["m"],"results":[{row}]}}', encoding="utf-8")
    assert main(["compare", str(path), str(path)]) == 2
    assert "no usable 'm' score" in capsys.readouterr().err
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000, encoding="utf-8")
    assert main(["compare", str(deep), str(deep)]) == 2
    assert "not valid JSON" in capsys.readouterr().err


# --- truncation, usage and version ------------------------------------------


class StubClient:
    """Stands in for the SDK client; the second reply is cut off."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        prompt = request["messages"][0]["content"]
        cut = prompt == "in1"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="in" if cut else prompt)],
            stop_reason="max_tokens" if cut else "end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=4),
        )


def test_generate_detailed_marks_a_cut_off_reply():
    model = AnthropicModel(client=StubClient(), max_tokens=7)
    assert model.generate_detailed("in1") == Generation(
        text="in", stop_reason="max_tokens", truncated=True, input_tokens=10, output_tokens=4
    )
    assert model.generate_detailed("in0").truncated is False
    assert model.generate("in0") == "in0"


def test_truncation_usage_and_version_are_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    client = StubClient()
    captured: dict[str, Any] = {}

    def build(
        spec: str,
        system: str | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
    ) -> Any:
        captured["max_tokens"] = max_tokens
        return AnthropicModel(model="stub", client=client, max_tokens=max_tokens or 4096)

    monkeypatch.setattr("evalbench.cli.build_model", build)
    code = main([
        "run", "--dataset", str(numbered(tmp_path, 3)), "--model", "anthropic:stub",
        "--max-tokens", "7", "--concurrency", "1", "--out-dir", str(tmp_path / "o"),
    ])
    assert code == 0
    assert captured["max_tokens"] == 7
    assert {request["max_tokens"] for request in client.requests} == {7}
    streams = capsys.readouterr()
    assert "Truncated: 1" in streams.out
    assert "warning: 1 of 3 outputs were cut off" in streams.err
    assert "usage: 3 requests, 30 input tokens, 12 output tokens" in streams.err

    data = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert data["evalbench_version"] == __version__
    assert data["truncated"] == 1
    assert data["usage"] == {"requests": 3, "input_tokens": 30, "output_tokens": 12}
    assert [row["truncated"] for row in data["results"]] == [False, True, False]
    assert data["results"][1]["stop_reason"] == "max_tokens"
    assert data["results"][1]["usage"] == {"input_tokens": 10, "output_tokens": 4}
    markdown = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert "- Truncated: 1" in markdown
    assert "[truncated] in" in markdown
    assert "- Token usage: 30 input, 12 output over 3 requests" in markdown


def test_a_refused_request_is_an_error_whose_tokens_are_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    class RefusingClient(StubClient):
        def create(self, **request: Any) -> SimpleNamespace:
            reply = super().create(**request)
            if request["messages"][0]["content"] == "in1":
                reply.stop_reason = "refusal"
            return reply

    model = AnthropicModel(model="stub", client=RefusingClient())
    monkeypatch.setattr("evalbench.cli.build_model", lambda *args, **options: model)
    code = main([
        "run", "--dataset", str(numbered(tmp_path, 3)), "--model", "anthropic:stub",
        "--concurrency", "1", "--out-dir", str(tmp_path / "o"),
    ])
    assert code == 1
    assert "usage: 3 requests, 30 input tokens, 12 output tokens" in capsys.readouterr().err
    data = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert data["usage"] == model.usage == {"requests": 3, "input_tokens": 30, "output_tokens": 12}
    assert data["errors"] == 1
    refused = data["results"][1]
    assert refused["error"] == "ModelError: the model declined to answer this request"
    assert (refused["output"], refused["scores"]) == ("", {})
    assert refused["usage"] == {"input_tokens": 10, "output_tokens": 4}


def test_models_without_usage_report_null(tmp_path: Path):
    assert main(["run", "--dataset", str(DATASET), "--model", "echo", "--out-dir", str(tmp_path)]) in (0, 1)
    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert data["usage"] is None
    assert data["truncated"] == 0
    assert data["results"][0]["usage"] is None


@pytest.mark.parametrize("value", ["0", "-3"])
def test_max_tokens_must_be_positive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
):
    code = main([
        "run", "--dataset", str(DATASET), "--model", "echo", "--max-tokens", value,
        "--out-dir", str(tmp_path),
    ])
    assert code == 2
    assert "--max-tokens must be a positive integer" in capsys.readouterr().err


def test_compare_warns_when_versions_differ(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    def report(name: str, version: str | None) -> str:
        data: dict[str, Any] = {
            "metrics": ["m"],
            "results": [
                {"id": "a", "input": "x", "expected": ["y"], "scores": {"m": 1}, "error": None}
            ],
        }
        if version is not None:
            data["evalbench_version"] = version
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
        return str(tmp_path / name)

    same = report("same.json", "0.2.0")
    assert main(["compare", same, same]) == 0
    assert "different evalbench versions" not in capsys.readouterr().out
    assert main(["compare", report("old.json", None), same]) == 0
    out = capsys.readouterr().out
    assert "different evalbench versions (before 0.2.0 and 0.2.0)" in out
    assert main(["compare", same, report("new.json", "0.3.0"), "--json"]) == 0
    assert "0.2.0 and 0.3.0" in json.loads(capsys.readouterr().out)["warnings"][0]


# --- partial results and --resume -------------------------------------------


def test_every_result_is_appended_to_results_jsonl(tmp_path: Path):
    out = tmp_path / "o"
    assert main(["run", "--dataset", str(numbered(tmp_path)), "--model", "echo", "--out-dir", str(out)]) == 0
    header, *rows = read_lines(out / "results.jsonl")
    assert header["evalbench_results"] == 1
    assert header["model"] == "echo"
    assert sorted(row["id"] for row in rows) == ["q0", "q1", "q2", "q3", "q4"]
    assert all(row["scores"]["exact_match"] == 1.0 for row in rows)


def test_results_are_saved_as_each_example_finishes():
    seen_on_disk: list[int] = []
    order: list[str] = []

    def on_complete(result: ExampleResult) -> None:
        order.append(result.id)
        seen_on_disk.append(len(order))

    examples = [Example(id=str(n), input=str(n), expected=(str(n),)) for n in range(4)]
    run = run_eval(
        examples, EchoModel(), resolve_metrics(["exact_match"]), concurrency=2,
        on_complete=on_complete,
    )
    assert sorted(order) == ["0", "1", "2", "3"]
    assert seen_on_disk == [1, 2, 3, 4]
    assert [result.id for result in run.results] == ["0", "1", "2", "3"]


def test_an_interrupted_run_keeps_its_results_and_resume_skips_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    dataset = numbered(tmp_path)
    out = tmp_path / "o"
    args = [
        "run", "--dataset", str(dataset), "--model", "x", "--concurrency", "1",
        "--out-dir", str(out),
    ]
    first = CountingModel(stop_at=2)
    use_model(monkeypatch, first)
    assert main(args) == 130
    assert "interrupted: 2 of 5 results are saved" in capsys.readouterr().err
    assert [row["id"] for row in read_lines(out / "results.jsonl")[1:]] == ["q0", "q1"]
    assert not (out / "report.json").exists()

    second = CountingModel()
    use_model(monkeypatch, second)
    assert main([*args, "--resume", "--progress"]) == 0
    streams = capsys.readouterr()
    assert second.prompts == ["in2", "in3", "in4"]
    assert "resuming: 2 of 5 examples already done" in streams.err
    assert "[5/5] q4: ok" in streams.err
    assert "Resumed:  2 results reused" in streams.out
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in data["results"]] == ["q0", "q1", "q2", "q3", "q4"]
    assert data["resumed"] == 2
    assert data["aggregate"]["exact_match"] == 1.0
    assert len(read_lines(out / "results.jsonl")) == 6

    # Without --resume the same folder starts again from nothing.
    third = CountingModel()
    use_model(monkeypatch, third)
    assert main(args) == 0
    assert len(third.prompts) == 5


def test_requests_in_flight_at_an_interrupt_are_still_handed_over():
    class SlowModel(CountingModel):
        def generate(self, prompt: str) -> str:
            time.sleep(0.05)
            return super().generate(prompt)

    model = SlowModel()
    saved: list[str] = []

    def on_complete(result: ExampleResult) -> None:
        saved.append(result.id)
        if len(saved) == 1:
            raise KeyboardInterrupt

    examples = [Example(id=str(n), input=str(n), expected=(str(n),)) for n in range(8)]
    with pytest.raises(KeyboardInterrupt):
        run_eval(
            examples, model, resolve_metrics(["exact_match"]), concurrency=2,
            on_complete=on_complete,
        )
    assert len(saved) >= 2
    assert len(saved) < len(examples)
    assert sorted(saved) == sorted(model.prompts)


def test_resume_retries_errors_and_ignores_a_cut_off_last_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dataset = numbered(tmp_path, 4)
    out = tmp_path / "o"
    out.mkdir()
    settings = run_settings("counting", None, None)

    def result(id_: str, input_: str, error: str | None = None) -> ExampleResult:
        return ExampleResult(
            id=id_, input=input_, expected=("old",), output="" if error else input_,
            scores={} if error else {"exact_match": 0.0}, latency_seconds=0.1, error=error,
        )

    with PartialWriter(out / "results.jsonl", settings) as writer:
        writer.write(result("q0", "in0"))
        writer.write(result("q1", "in1", error="ModelError: overloaded"))
        writer.write(result("q2", "a different input"))
        writer.write(result("gone", "x"))
    with (out / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"id": "q3", "input": "in3", "expec')

    model = CountingModel()
    use_model(monkeypatch, model)
    code = main([
        "run", "--dataset", str(dataset), "--model", "x", "--concurrency", "1",
        "--out-dir", str(out), "--resume", "--no-progress",
    ])
    assert code == 0
    # q0 is reused; q1 errored, q2 changed and q3 was never finished.
    assert model.prompts == ["in1", "in2", "in3"]
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    # The reused output is scored against today's references, not the stored ones.
    assert data["results"][0]["expected"] == ["in0"]
    assert data["results"][0]["scores"] == {"exact_match": 1.0, "token_f1": 1.0}
    # "gone" is not in this dataset; its saved result is kept for a run that has it.
    assert [row["id"] for row in read_lines(out / "results.jsonl")[1:]] == [
        "q0", "gone", "q1", "q2", "q3",
    ]


def test_resume_refuses_results_from_another_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = numbered(tmp_path, 2)
    out = tmp_path / "o"
    assert main(["run", "--dataset", str(dataset), "--model", "echo", "--out-dir", str(out)]) == 0
    before = (out / "results.jsonl").read_text(encoding="utf-8")
    code = main([
        "run", "--dataset", str(dataset), "--model", f"rule:{RULES}", "--out-dir", str(out),
        "--resume",
    ])
    assert code == 2
    assert 'cannot resume, it was written with model = "echo"' in capsys.readouterr().err
    assert (out / "results.jsonl").read_text(encoding="utf-8") == before


def test_resume_without_earlier_results_is_a_normal_run(tmp_path: Path):
    out = tmp_path / "o"
    code = main([
        "run", "--dataset", str(numbered(tmp_path, 2)), "--model", "echo", "--out-dir", str(out),
        "--resume",
    ])
    assert code == 0
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["resumed"] == 0


def test_load_partial_rejects_other_files(tmp_path: Path):
    settings = run_settings("echo", None, None)
    path = tmp_path / "results.jsonl"
    assert load_partial(path, settings) == {}
    path.write_text("", encoding="utf-8")
    assert load_partial(path, settings) == {}
    path.write_text('{"something": "else"}\n{}\n', encoding="utf-8")
    with pytest.raises(PartialResultsError, match="not an evalbench results file"):
        load_partial(path, settings)
    path.write_text('{"evalbench_results": 1, "model": "echo", "system": null, '
                    '"max_tokens": null}\nnot json\n{"id": 1}\n', encoding="utf-8")
    with pytest.raises(PartialResultsError, match="results.jsonl:2: not valid JSON"):
        load_partial(path, settings)
    PartialWriter(path, settings).close()
    assert load_partial(path, settings) == {}
    with pytest.raises(PartialResultsError, match="max_tokens"):
        load_partial(path, run_settings("echo", None, 100))


# --- --group-by --------------------------------------------------------------


def grouped_dataset(tmp_path: Path) -> Path:
    return write_dataset(
        tmp_path / "grouped.jsonl",
        {"id": "a", "input": "x", "expected": "x", "topic": "math"},
        {"id": "b", "input": "y", "expected": "no", "topic": "math"},
        {"id": "c", "input": "z", "expected": "z", "topic": "geo"},
        {"id": "d", "input": "w", "expected": "w", "level": 2},
    )


def test_group_by_reports_means_per_group(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "o"
    code = main([
        "run", "--dataset", str(grouped_dataset(tmp_path)), "--model", "echo",
        "--metrics", "exact_match", "--group-by", "topic", "--out-dir", str(out),
    ])
    assert code == 0
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["group_by"] == "topic"
    assert data["groups"] == {
        "math": {"examples": 2, "errors": 0, "aggregate": {"exact_match": 0.5}},
        "geo": {"examples": 1, "errors": 0, "aggregate": {"exact_match": 1.0}},
        "(missing)": {"examples": 1, "errors": 0, "aggregate": {"exact_match": 1.0}},
    }
    assert data["results"][0]["metadata"] == {"topic": "math"}
    printed = capsys.readouterr().out
    assert "topic      examples  errors  exact_match" in printed
    assert "math              2       0        0.500" in printed
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "## Scores by `topic`" in markdown
    assert "| math | 2 | 0 | 0.500 |" in markdown


def test_group_names_for_values_that_are_not_strings():
    def result(value: Any) -> ExampleResult:
        return ExampleResult(
            id="i", input="", expected=("x",), output="", scores={"m": 1.0},
            latency_seconds=0.0, metadata={"k": value},
        )

    groups = group_scores([result(2), result(True), result(None), result("2")], ["m"], "k")
    assert {name: group.examples for name, group in groups.items()} == {
        "2": 2, "true": 1, "(missing)": 1,
    }


def test_no_groups_without_group_by(tmp_path: Path):
    run = run_eval(load_jsonl(grouped_dataset(tmp_path)), EchoModel(), resolve_metrics(["exact_match"]))
    assert run.to_dict()["groups"] == {}
    assert run.to_dict()["group_by"] is None
    assert "## Scores by" not in render_markdown(run)


# --- rescore ----------------------------------------------------------------


def test_rescore_adds_metrics_without_calling_a_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "o"
    assert main([
        "run", "--dataset", str(grouped_dataset(tmp_path)), "--model", "echo",
        "--metrics", "exact_match", "--out-dir", str(out),
    ]) == 0
    original = (out / "report.json").read_text(encoding="utf-8")
    capsys.readouterr()

    def no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("rescore must not build a model")

    monkeypatch.setattr("evalbench.cli.build_model", no_model)
    code = main([
        "rescore", str(out / "report.json"), "--metrics", "contains,token_f1",
        "--group-by", "topic",
    ])
    assert code == 0
    assert "Wrote " in capsys.readouterr().out
    assert (out / "report.json").read_text(encoding="utf-8") == original
    data = json.loads((out / "rescored" / "report.json").read_text(encoding="utf-8"))
    assert data["metrics"] == ["contains", "token_f1"]
    assert data["model"] == "echo"
    assert data["rescored_from"] == __version__
    assert data["aggregate"] == {"contains": 0.75, "token_f1": 0.75}
    assert data["groups"]["math"]["aggregate"] == {"contains": 0.5, "token_f1": 0.5}
    assert [row["output"] for row in data["results"]] == ["x", "y", "z", "w"]


def test_rescore_reads_a_report_from_0_1_0_with_its_own_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    old = Path(__file__).resolve().parent / "data" / "report_v0.1.0.json"
    assert main(["rescore", str(old), "--out-dir", str(tmp_path / "new")]) == 0
    data = json.loads((tmp_path / "new" / "report.json").read_text(encoding="utf-8"))
    assert data["metrics"] == json.loads(old.read_text(encoding="utf-8"))["metrics"]
    assert data["rescored_from"] == "before 0.2.0"
    assert data["evalbench_version"] == __version__
    capsys.readouterr()
    assert main(["compare", str(old), str(tmp_path / "new" / "report.json")]) == 0
    assert "different evalbench versions" in capsys.readouterr().out


def test_rescore_keeps_generation_errors_and_honours_fail_under(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    report = tmp_path / "report.json"
    rows = [
        {"id": "a", "input": "q", "expected": ["1,000"], "output": "1000", "scores": {"exact_match": 0.0}, "error": None},
        {"id": "b", "input": "q", "expected": ["x"], "output": "", "scores": {}, "error": "ModelError: down"},
    ]
    report.write_text(json.dumps({"model": "m", "metrics": ["exact_match"], "results": rows}), encoding="utf-8")
    code = main(["rescore", str(report), "--fail-under", "exact_match=0.9"])
    assert code == 3
    data = json.loads((tmp_path / "rescored" / "report.json").read_text(encoding="utf-8"))
    assert data["results"][0]["scores"] == {"exact_match": 1.0}
    assert data["results"][1]["error"] == "ModelError: down"
    assert data["aggregate"] == {"exact_match": 0.5}
    assert "FAIL  exact_match 0.5" in capsys.readouterr().out


def test_rescore_rejects_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["rescore", str(tmp_path / "missing.json")]) == 2
    assert "report not found" in capsys.readouterr().err
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"metrics": ["exact_match"], "results": [{"id": "a"}]}), encoding="utf-8")
    assert main(["rescore", str(report)]) == 2
    assert "results[0]: missing 'input'" in capsys.readouterr().err
    assert main(["rescore", str(report), "--metrics", "bleu"]) == 2
    assert "unknown metric" in capsys.readouterr().err
    assert main(["rescore", str(report), "--out-dir", str(tmp_path)]) == 2
    assert "choose another folder" in capsys.readouterr().err


def _report(tmp_path: Path, expected: str, error: str | None = None) -> Path:
    rows = [
        {"id": "a", "input": "q", "expected": ["Paris"], "output": "Paris", "scores": {}, "error": None},
        {"id": "b", "input": "q", "expected": ["x", expected], "output": "" if error else "x",
         "scores": {}, "error": error},
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"model": "m", "metrics": ["contains"], "results": rows}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("pattern", "message"),
    [("C++(a", "invalid regular expression"), ("(a+)+", "regular expression")],
)
@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_rescore_checks_every_pattern_before_it_writes_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pattern: str, message: str, extra: list[str]
):
    """`run` stopped with exit code 2; `rescore` wrote a report with errors in it."""
    report = _report(tmp_path, pattern)
    assert main(["rescore", str(report), "--metrics", "regex_match", *extra]) == 2
    streams = capsys.readouterr()
    assert "error: report.json: example 'b': regex_match: " in streams.err
    assert message in streams.err and streams.out == ""
    assert not (tmp_path / "rescored").exists()


def test_rescore_with_patterns_that_are_fine_or_not_used(tmp_path: Path):
    report = _report(tmp_path, r"^\d+$")
    assert main(["rescore", str(report), "--metrics", "regex_match"]) == 0
    report = _report(tmp_path, "C++(a")
    assert main(["rescore", str(report), "--metrics", "contains"]) == 0
    # The model failed on "b", so nothing is scored with its pattern.
    report = _report(tmp_path, "C++(a", error="ModelError: down")
    assert main(["rescore", str(report), "--metrics", "regex_match"]) == 1


# --- running as a module ----------------------------------------------------


def test_python_dash_m_prints_the_version():
    done = subprocess.run(
        [sys.executable, "-m", "evalbench", "--version"],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0
    assert done.stdout.strip() == f"evalbench {__version__}"
