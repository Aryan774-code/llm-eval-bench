"""The Claude base URL: where requests go, and that the key goes nowhere else.

These tests use the real ``anthropic`` SDK against a stub of the Messages API
on 127.0.0.1. No request leaves the machine.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
from stub_api import sent_key, stub_api

from evalbench.cli import main
from evalbench.models import AnthropicModel, ModelError, build_model, resolve_base_url

pytest.importorskip("anthropic")

KEY = "sk-test-not-a-real-key-123"


@pytest.fixture(autouse=True)
def _environment(local_only: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every address a socket of this process connects to during the test."""
    seen: list[Any] = []
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        seen.append(address)
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    return seen


def test_the_option_sends_requests_and_the_key_to_that_address_only(connections: list[Any]):
    with stub_api("Paris") as chosen, stub_api("wrong server") as other:
        model = AnthropicModel(model="claude-stub", base_url=chosen.url, system="Be brief.")
        generation = model.generate_detailed("What is the capital of France?")
        assert generation.text == "Paris"
        assert (generation.input_tokens, generation.output_tokens) == (11, 7)
        assert len(chosen.requests) == 1 and other.requests == []
        path, headers, body = chosen.requests[0]
    assert path == "/v1/messages"
    assert sent_key(headers) == KEY
    assert headers["anthropic-version"]
    assert body == {
        "model": "claude-stub",
        "max_tokens": 4096,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
    }
    assert connections, "the socket spy saw nothing, so it proves nothing"
    assert {address[:2] for address in connections} == {("127.0.0.1", chosen.port)}


def test_the_environment_variable_is_used_when_there_is_no_option(
    monkeypatch: pytest.MonkeyPatch, connections: list[Any]
):
    with stub_api("from the environment") as api:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
        assert build_model("anthropic:claude-stub").generate("hi") == "from the environment"
        assert sent_key(api.requests[0][1]) == KEY
    assert {address[:2] for address in connections} == {("127.0.0.1", api.port)}


def test_the_option_wins_over_the_environment_variable(
    monkeypatch: pytest.MonkeyPatch, connections: list[Any]
):
    with stub_api("from the option") as chosen, stub_api("from the environment") as other:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", other.url)
        model = build_model("anthropic:claude-stub", base_url=chosen.url)
        assert model.generate("hi") == "from the option"
        assert other.requests == []
    assert {address[:2] for address in connections} == {("127.0.0.1", chosen.port)}


def test_a_base_url_with_a_path_prefix_keeps_it():
    with stub_api("ok") as api:
        model = AnthropicModel(model="m", base_url=api.url + "/gateway/")
        # The stub only answers /v1/messages, so the prefixed path is a 404 from it.
        with pytest.raises(ModelError, match="Anthropic request failed"):
            model.generate("hi")
        assert api.requests[0][0] == "/gateway/v1/messages"


@pytest.mark.parametrize("address", ["127.0.0.1:8080", "ftp://example.test", "localhost"])
def test_an_address_that_is_not_http_is_refused(address: str, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ModelError, match="must start with http:// or https://"):
        resolve_base_url(address)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
    with pytest.raises(ModelError, match="ANTHROPIC_BASE_URL"):
        build_model("anthropic")


def test_no_address_means_the_default_of_the_sdk(monkeypatch: pytest.MonkeyPatch):
    assert resolve_base_url(None) is None
    assert resolve_base_url("  ") is None
    monkeypatch.setenv("ANTHROPIC_BASE_URL", " http://127.0.0.1:1/ ")
    assert resolve_base_url(None) == "http://127.0.0.1:1/"
    assert resolve_base_url("https://gateway.test") == "https://gateway.test"


def write_dataset(tmp_path: Path) -> Path:
    path = tmp_path / "qa.jsonl"
    path.write_text(
        '{"id": "a", "input": "capital of France?", "expected": "Paris"}\n'
        '{"id": "b", "input": "capital of Italy?", "expected": "Rome"}\n',
        encoding="utf-8",
    )
    return path


def test_cli_base_url_runs_a_dataset_against_the_stub_and_keeps_the_key_out_of_every_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], connections: list[Any]
):
    def reply(body: dict[str, Any]) -> str:
        return "Paris" if "France" in body["messages"][0]["content"] else "Rome"

    out = tmp_path / "out"
    with stub_api(reply) as api:
        code = main([
            "run", "--dataset", str(write_dataset(tmp_path)), "--model", "anthropic:claude-stub",
            "--base-url", api.url, "--out-dir", str(out), "--no-progress", "--json",
        ])
        assert len(api.requests) == 2
    assert code == 0
    captured = capsys.readouterr()
    printed = json.loads(captured.out)
    assert printed["aggregate"]["exact_match"] == 1.0
    assert printed["usage"] == {"requests": 2, "input_tokens": 22, "output_tokens": 14}
    assert {address[:2] for address in connections} == {("127.0.0.1", api.port)}
    written = "".join(path.read_text(encoding="utf-8") for path in out.iterdir())
    assert KEY not in written + captured.out + captured.err
    assert api.url not in written  # the address is a setting, not part of the report


def test_cli_an_error_from_the_server_is_an_example_error_without_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    def reply(body: dict[str, Any]) -> dict[str, Any]:
        return {
            "_status": 401,
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid x-api-key"},
        }

    out = tmp_path / "out"
    with stub_api(reply) as api:
        code = main([
            "run", "--dataset", str(write_dataset(tmp_path)), "--model", "anthropic:claude-stub",
            "--base-url", api.url, "--out-dir", str(out), "--no-progress", "--concurrency", "1",
        ])
    assert code == 1
    report = (out / "report.json").read_text(encoding="utf-8")
    assert "AuthenticationError" in report
    captured = capsys.readouterr()
    assert KEY not in report + captured.out + captured.err


def test_cli_a_bad_base_url_stops_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], connections: list[Any]
):
    out = tmp_path / "out"
    code = main([
        "run", "--dataset", str(write_dataset(tmp_path)), "--model", "anthropic",
        "--base-url", "gateway.local:8080", "--out-dir", str(out),
    ])
    assert code == 2
    assert "must start with http:// or https://" in capsys.readouterr().err
    assert connections == []
