"""The ``command`` model: another program answers, one run per example."""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

from evalbench.cli import main
from evalbench.models import CommandModel, ModelError, build_model

ROOT = Path(__file__).resolve().parent.parent

# A fake executable. What it does is chosen by its first argument.
FAKE = textwrap.dedent(
    """
    import json, sys, time
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "echo":
        print("  answer: " + " | ".join(rest) + "  ")
    elif mode == "stdin":
        sys.stdout.buffer.write(b"read: " + sys.stdin.buffer.read())
    elif mode == "json":
        print(json.dumps({"answer": rest[0].upper(), "n": 3, "ok": True, "none": None,
                          "items": [{"text": "first"}, {"text": "second"}],
                          "lines": ["one", "two"], "nested": {"deep": {"value": "found"}}}))
    elif mode == "fail":
        sys.stderr.write("something broke: " + "x" * 2000 + " the end\\n")
        sys.exit(int(rest[0]))
    elif mode == "sleep":
        time.sleep(30)
    elif mode == "bytes":
        sys.stdout.buffer.write(b"\\xff\\xfe not utf-8")
    elif mode == "notjson":
        print("this is not JSON")
    elif mode == "argv":
        print(json.dumps(rest))
    elif mode == "env":
        import os
        print(os.environ.get(rest[0], "unset"))
    elif mode == "cwd":
        import os
        print(os.path.basename(os.getcwd()))
    """
)


@pytest.fixture
def fake(tmp_path: Path) -> Path:
    path = tmp_path / "fake_tool.py"
    path.write_text(FAKE, encoding="utf-8")
    return path


def command(fake: Path, *arguments: str, **options: object) -> CommandModel:
    return CommandModel([sys.executable, str(fake), *arguments], **options)  # type: ignore[arg-type]


def test_the_question_replaces_the_placeholder_and_stdout_is_the_answer(fake: Path):
    model = command(fake, "echo", "--q", "{input}", "tail")
    assert model.generate("What is up?") == "answer: --q | What is up? | tail"
    assert model.name == "command:command"


def test_the_placeholder_may_be_part_of_an_argument(fake: Path):
    model = command(fake, "echo", "--question={input}")
    assert model.generate("a b") == "answer: --question=a b"


@pytest.mark.parametrize(
    "question",
    [
        'quotes " and \' inside',
        "$(echo injected) `id` ; rm -rf / && echo | cat > out",
        "%PATH% ^& echo hi",
        "-starts-with-a-dash",
        "ünïcödé 日本語 🙂",
        "two\nlines",
        "{input}",
        "",
    ],
)
def test_a_question_is_one_argument_whatever_is_in_it(fake: Path, question: str):
    """No shell is involved, so nothing in a question is expanded or split."""
    model = command(fake, "argv", "{input}")
    assert json.loads(model.generate(question)) == [question]


def test_the_question_can_go_to_standard_input(fake: Path):
    model = command(fake, "stdin", input_mode="stdin")
    assert model.generate("über question\nline two") == "read: über question\nline two"


def test_a_json_path_picks_the_answer_out_of_json_output(fake: Path):
    assert command(fake, "json", "{input}", json_path="answer").generate("paris") == "PARIS"
    assert command(fake, "json", "{input}", json_path="items.1.text").generate("x") == "second"
    assert command(fake, "json", "{input}", json_path="nested.deep.value").generate("x") == "found"
    assert command(fake, "json", "{input}", json_path="n").generate("x") == "3"
    assert command(fake, "json", "{input}", json_path="ok").generate("x") == "true"
    assert command(fake, "json", "{input}", json_path="lines").generate("x") == "one\ntwo"


def test_several_json_paths_are_tried_in_order(fake: Path):
    model = command(fake, "json", "{input}", json_path=["final_answer", "answer", "n"])
    assert model.generate("rome") == "ROME"


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("missing", "has no 'missing'"),
        ("items.7.text", "has no 'items.7.text'"),
        ("answer.deeper", "has no 'answer.deeper'"),
        ("none", "cannot be used as an answer"),
        ("nested", "cannot be used as an answer"),
        ("items", "cannot be used as an answer"),
    ],
)
def test_a_json_path_that_leads_nowhere_is_an_error_not_a_guess(
    fake: Path, path: str, message: str
):
    with pytest.raises(ModelError, match=message):
        command(fake, "json", "{input}", json_path=path).generate("x")


def test_output_that_is_not_json_is_an_error_when_a_path_is_set(fake: Path):
    with pytest.raises(ModelError, match="is not valid JSON"):
        command(fake, "notjson", "{input}", json_path="answer").generate("x")


def test_a_failing_command_is_an_error_with_the_end_of_its_stderr(fake: Path):
    with pytest.raises(ModelError) as raised:
        command(fake, "fail", "3", "{input}").generate("secret question text")
    message = str(raised.value)
    assert "exited with code 3" in message
    assert message.endswith("the end")
    assert len(message) < 500
    assert "secret question text" not in message


def test_other_exit_codes_can_be_accepted(fake: Path):
    model = command(fake, "fail", "3", "{input}", ok_exit_codes=[0, 3])
    assert model.generate("x") == ""


def test_a_command_that_runs_too_long_is_stopped(fake: Path):
    import time

    model = command(fake, "sleep", "{input}", timeout_seconds=0.5)
    started = time.perf_counter()
    with pytest.raises(ModelError, match="did not finish within 0.5 s"):
        model.generate("x")
    assert time.perf_counter() - started < 10


def test_output_that_is_not_utf8_is_an_error(fake: Path):
    with pytest.raises(ModelError, match="not valid UTF-8"):
        command(fake, "bytes", "{input}").generate("x")


def test_a_nul_character_in_the_question_is_an_error_not_a_crash(fake: Path):
    with pytest.raises(ModelError, match="NUL"):
        command(fake, "echo", "{input}").generate("a\x00b")


def test_extra_environment_and_working_folder(fake: Path, tmp_path: Path):
    folder = tmp_path / "workdir"
    folder.mkdir()
    model = command(fake, "env", "FAKE_SETTING", "{input}", env={"FAKE_SETTING": "on"})
    assert model.generate("x") == "on"
    assert command(fake, "cwd", "{input}", cwd=folder).generate("x") == "workdir"


def test_the_values_of_env_do_not_reach_the_fingerprint_or_errors(fake: Path):
    first = command(fake, "fail", "1", "{input}", env={"API_TOKEN": "tok-one-123"})
    second = command(fake, "fail", "1", "{input}", env={"API_TOKEN": "tok-two-456"})
    assert first.fingerprint == second.fingerprint
    with pytest.raises(ModelError) as raised:
        first.generate("x")
    assert "tok-one-123" not in str(raised.value)
    assert command(fake, "echo", "{input}").fingerprint != first.fingerprint


@pytest.mark.parametrize(
    ("argv", "options", "message"),
    [
        ("python tool.py {input}", {}, "must be a non-empty list of strings"),
        ([], {}, "must be a non-empty list of strings"),
        (["x", 3], {}, "must be a non-empty list of strings"),
        ([sys.executable, "tool.py"], {}, "no argument contains {input}"),
        ([sys.executable, "{input}"], {"input_mode": "stdin"}, 'although "input" is "stdin"'),
        ([sys.executable, "{input}"], {"input_mode": "pipe"}, "'input' must be"),
        ([sys.executable, "{input}"], {"timeout_seconds": 0}, "'timeout_seconds' must be"),
        ([sys.executable, "{input}"], {"timeout_seconds": True}, "'timeout_seconds' must be"),
        ([sys.executable, "{input}"], {"ok_exit_codes": []}, "'ok_exit_codes' must be"),
        ([sys.executable, "{input}"], {"json_path": ""}, "'json_path' must be"),
        ([sys.executable, "{input}"], {"json_path": []}, "'json_path' must be"),
        ([sys.executable, "{input}"], {"json_path": 5}, "'json_path' must be"),
        ([sys.executable, "{input}"], {"json_path": ["a", 5]}, "'json_path' must be"),
        ([sys.executable, "{input}"], {"json_path": {"a": 1}}, "'json_path' must be"),
        ([sys.executable, "{input}"], {"env": {"A": 1}}, "'env' must map"),
        (["no-such-program-evalbench", "{input}"], {}, "was not found on PATH"),
    ],
)
def test_a_bad_configuration_is_refused_when_the_model_is_built(
    argv: object, options: dict[str, object], message: str
):
    with pytest.raises(ModelError, match=message):
        CommandModel(argv, **options)  # type: ignore[arg-type]


def write_config(tmp_path: Path, fake: Path, **keys: object) -> Path:
    config = tmp_path / "tool.json"
    data = {"argv": [sys.executable, str(fake), "json", "{input}"], "json_path": "answer", **keys}
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


def test_a_configuration_file_builds_the_model(tmp_path: Path, fake: Path):
    model = build_model(f"command:{write_config(tmp_path, fake)}")
    assert model.name == "command:tool"
    assert model.generate("oslo") == "OSLO"
    named = build_model(f"command:{write_config(tmp_path, fake, name='my tool')}")
    assert named.name == "command:my tool"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ('{"json_path": "a"}', "'argv' is required"),
        ('{"argv": ["x", "{input}"], "shell": true}', "unknown key 'shell'"),
        ('{"argv": ["x", "{input}"], "name": ""}', "'name' must be"),
    ],
)
def test_a_bad_configuration_file_names_the_problem(tmp_path: Path, text: str, message: str):
    config = tmp_path / "bad.json"
    config.write_text(text, encoding="utf-8")
    with pytest.raises(ModelError, match=message):
        build_model(f"command:{config}")


def test_a_missing_configuration_file_and_a_missing_path():
    with pytest.raises(ModelError, match="command configuration not found"):
        build_model("command:/no/such/file.json")
    with pytest.raises(ModelError, match="needs a configuration file"):
        build_model("command")


def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "qa.jsonl"
    path.write_text(
        '{"id": "a", "input": "paris", "expected": "PARIS"}\n'
        '{"id": "b", "input": "rome", "expected": "ROME"}\n',
        encoding="utf-8",
    )
    return path


def test_cli_runs_a_command_model_over_a_dataset(
    tmp_path: Path, fake: Path, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(dataset(tmp_path)), "--out-dir", str(out), "--no-progress",
        "--model", f"command:{write_config(tmp_path, fake)}", "--metrics", "exact_match",
    ])
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["model"] == "command:tool"
    assert report["aggregate"] == {"exact_match": 1.0}
    assert [result["output"] for result in report["results"]] == ["PARIS", "ROME"]


def test_cli_records_a_failing_command_as_an_example_error(
    tmp_path: Path, fake: Path, capsys: pytest.CaptureFixture[str]
):
    config = tmp_path / "failing.json"
    config.write_text(
        json.dumps({"argv": [sys.executable, str(fake), "fail", "4", "{input}"]}), encoding="utf-8"
    )
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(dataset(tmp_path)), "--out-dir", str(out), "--no-progress",
        "--model", f"command:{config}",
    ])
    assert code == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["errors"] == 2
    assert report["results"][0]["error"].startswith("ModelError: ")
    assert "exited with code 4" in report["results"][0]["error"]


def test_cli_stops_before_the_run_when_the_program_is_not_installed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    config = tmp_path / "gone.json"
    config.write_text('{"argv": ["no-such-program-evalbench", "{input}"]}', encoding="utf-8")
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(dataset(tmp_path)), "--out-dir", str(out),
        "--model", f"command:{config}",
    ])
    assert code == 2
    assert "was not found on PATH" in capsys.readouterr().err
    assert not (out / "report.json").exists()


def test_resume_refuses_results_made_with_another_command(
    tmp_path: Path, fake: Path, capsys: pytest.CaptureFixture[str]
):
    out = tmp_path / "out"
    arguments = [
        "run", "--dataset", str(dataset(tmp_path)), "--out-dir", str(out), "--no-progress",
        "--metrics", "exact_match", "--model",
    ]
    assert main([*arguments, f"command:{write_config(tmp_path, fake)}"]) == 0
    assert main([*arguments, f"command:{write_config(tmp_path, fake)}", "--resume"]) == 0
    changed = write_config(tmp_path, fake, json_path="nested.deep.value")
    capsys.readouterr()
    assert main([*arguments, f"command:{changed}", "--resume"]) == 2
    assert "cannot resume" in capsys.readouterr().err


# --- the two example configurations, against stand-ins for the real tools -----

FAKE_DOCUQUERY = textwrap.dedent(
    """
    import argparse, json, sys
    parser = argparse.ArgumentParser(prog="docuquery")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--index", default=".docuquery/index.json")
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args()
    answers = {
        "How long are application logs stored?": "Application logs are stored for fourteen days.",
        "How long does a rollback take?": "A rollback takes about four minutes.",
        "Which command rolls back a release?": "Run `harbor release rollback` with the tag.",
    }
    answer = answers.get(args.question, "No indexed passage matches the question.")
    assert args.json and args.index == ".docuquery/index.json" and args.top_k == 4
    print(json.dumps({
        "schema_version": 1, "question": args.question, "answer": answer, "client": "extractive",
        "truncated": False, "stop_reason": None,
        "sources": [{"rank": 1, "score": 4.5, "source": "faq.txt", "start_line": 1,
                     "end_line": 13, "text": "..."}],
    }))
    """
)

FAKE_MINI_AGENT = textwrap.dedent(
    """
    import argparse, json
    parser = argparse.ArgumentParser(prog="mini-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("task")
    run.add_argument("--model", default="scripted")
    run.add_argument("--script")
    run.add_argument("--sandbox", default=".")
    run.add_argument("--json", action="store_true")
    args = parser.parse_args()
    assert args.json and args.script == "demo.json" and args.sandbox == "sandbox"
    total = "The widget order comes to 239.88." if "come to" in args.task else "I do not know."
    print(json.dumps({
        "schema_version": 1, "final_answer": total, "steps": 2, "stop_reason": "completed",
        "tool_calls": [{"name": "calculator", "arguments": {"expression": "12 * 19.99"}}],
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }))
    """
)


def test_the_docuquery_example_runs_against_a_stand_in(
    tmp_path: Path,
    fake_program: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
):
    fake_program("docuquery", FAKE_DOCUQUERY)
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(ROOT / "examples" / "command" / "docuquery_questions.jsonl"),
        "--model", f"command:{ROOT / 'examples' / 'command' / 'docuquery_ask.json'}",
        "--metrics", "contains,token_f1", "--out-dir", str(out), "--no-progress", "--json",
    ])
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["model"] == "command:docuquery-ask"
    assert printed["examples"] == 4 and printed["errors"] == 0
    assert printed["aggregate"]["contains"] == 0.75  # the stand-in knows three of the four
    by_id = {result["id"]: result for result in printed["results"]}
    assert by_id["rollback-time"]["output"] == "A rollback takes about four minutes."
    assert by_id["audit-logs"]["scores"]["contains"] == 0.0


def test_the_mini_agent_example_runs_against_a_stand_in(
    tmp_path: Path,
    fake_program: Callable[[str, str], Path],
    capsys: pytest.CaptureFixture[str],
):
    fake_program("mini-agent", FAKE_MINI_AGENT)
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(ROOT / "examples" / "command" / "mini_agent_tasks.jsonl"),
        "--model", f"command:{ROOT / 'examples' / 'command' / 'mini_agent.json'}",
        "--metrics", "contains", "--out-dir", str(out), "--no-progress", "--json",
    ])
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["model"] == "command:mini-agent"
    assert printed["aggregate"]["contains"] == 0.5
    assert printed["results"][0]["output"] == "The widget order comes to 239.88."


def test_the_example_configurations_only_use_known_keys():
    for name in ("docuquery_ask.json", "mini_agent.json"):
        data = json.loads((ROOT / "examples" / "command" / name).read_text(encoding="utf-8"))
        assert isinstance(data["argv"], list)
        assert any("{input}" in argument for argument in data["argv"])
        assert "--json" in data["argv"]
