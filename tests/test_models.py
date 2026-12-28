"""Tests for the model implementations.

The Anthropic adapter is exercised only through a stub client object. Nothing
in this file touches the network or the real SDK.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evalbench.models import (
    DEFAULT_MODEL,
    AnthropicModel,
    EchoModel,
    Model,
    ModelError,
    RuleModel,
    build_model,
)


class StubMessages:
    """Records ``create`` calls and returns a canned response."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response = response
        self._error = error

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class StubSDKClient:
    """Stands in for ``anthropic.Anthropic()``."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.messages = StubMessages(response, error)


def text_response(*texts: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text) for text in texts],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=10, output_tokens=4),
    )


def test_all_models_satisfy_the_protocol():
    assert isinstance(EchoModel(), Model)
    assert isinstance(RuleModel([]), Model)
    assert isinstance(AnthropicModel(client=StubSDKClient()), Model)


def test_echo_model_returns_the_prompt():
    assert EchoModel().generate("hello there") == "hello there"


# --- RuleModel --------------------------------------------------------------


def test_rule_model_uses_the_first_matching_rule():
    model = RuleModel([("capital of france", "Paris"), ("capital", "Somewhere")], default="?")
    assert model.generate("What is the CAPITAL of France?") == "Paris"
    assert model.generate("Name a capital city.") == "Somewhere"
    assert model.generate("What is 2 + 2?") == "?"


def test_rule_model_expands_group_references():
    model = RuleModel([(r"repeat (\w+)", r"\1 \1")])
    assert model.generate("please repeat hello") == "hello hello"


def test_rule_model_rejects_invalid_patterns():
    with pytest.raises(ModelError, match="invalid rule pattern"):
        RuleModel([("(unclosed", "x")])


def test_rule_model_loads_from_file(tmp_path: Path):
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps({"default": "none", "rules": [{"pattern": "ping", "response": "pong"}]}),
        encoding="utf-8",
    )
    model = RuleModel.from_file(path)
    assert model.generate("ping?") == "pong"
    assert model.generate("other") == "none"


@pytest.mark.parametrize("content", ["not json", "[]", '{"rules": [{"pattern": "x"}]}', "{}"])
def test_rule_model_rejects_malformed_files(tmp_path: Path, content: str):
    path = tmp_path / "rules.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ModelError):
        RuleModel.from_file(path)


def test_rule_model_reports_missing_file(tmp_path: Path):
    with pytest.raises(ModelError, match="rules file not found"):
        RuleModel.from_file(tmp_path / "missing.json")


# --- AnthropicModel (stub only) --------------------------------------------


def test_anthropic_model_sends_one_user_message():
    sdk = StubSDKClient(text_response("Paris"))
    model = AnthropicModel(model="test-model", client=sdk, max_tokens=64)

    assert model.generate("Capital of France?") == "Paris"
    assert sdk.messages.calls == [
        {
            "model": "test-model",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Capital of France?"}],
        }
    ]
    assert model.name == "anthropic:test-model"


def test_anthropic_model_passes_the_system_prompt_when_given():
    sdk = StubSDKClient(text_response("ok"))
    AnthropicModel(client=sdk, system="Answer in one word.").generate("hi")
    assert sdk.messages.calls[0]["system"] == "Answer in one word."


def test_anthropic_model_joins_text_blocks_and_skips_other_blocks():
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=" Hello "),
            SimpleNamespace(type="text", text="world "),
        ],
        stop_reason="end_turn",
        usage=None,
    )
    assert AnthropicModel(client=StubSDKClient(response)).generate("hi") == "Hello world"


def test_anthropic_model_accumulates_usage():
    model = AnthropicModel(client=StubSDKClient(text_response("ok")))
    model.generate("one")
    model.generate("two")
    assert model.usage == {"requests": 2, "input_tokens": 20, "output_tokens": 8}


def test_anthropic_model_name_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EVALBENCH_MODEL", raising=False)
    assert AnthropicModel(client=StubSDKClient()).model == DEFAULT_MODEL
    monkeypatch.setenv("EVALBENCH_MODEL", "model-from-env")
    assert AnthropicModel(client=StubSDKClient()).model == "model-from-env"
    assert AnthropicModel(model="explicit", client=StubSDKClient()).model == "explicit"


def test_anthropic_model_reports_refusals():
    model = AnthropicModel(client=StubSDKClient(text_response(stop_reason="refusal")))
    with pytest.raises(ModelError, match="declined"):
        model.generate("hi")


def test_anthropic_model_wraps_sdk_failures():
    model = AnthropicModel(client=StubSDKClient(error=TimeoutError("too slow")))
    with pytest.raises(ModelError, match="TimeoutError: too slow"):
        model.generate("hi")


def test_anthropic_model_without_key_fails_before_any_sdk_use(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY is not set"):
        AnthropicModel()


# --- build_model ------------------------------------------------------------


def test_build_model_echo():
    assert isinstance(build_model("echo"), EchoModel)


def test_build_model_rule(tmp_path: Path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"rules": [{"pattern": "a", "response": "b"}]}), encoding="utf-8")
    model = build_model(f"rule:{path}")
    assert isinstance(model, RuleModel)
    assert model.generate("a") == "b"


@pytest.mark.parametrize("spec", ["rule", "gpt", "echo:extra", ""])
def test_build_model_rejects_bad_specs(spec: str):
    with pytest.raises(ModelError):
        build_model(spec)


def test_build_model_anthropic_requires_a_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY is not set"):
        build_model("anthropic:some-model")


def test_rule_model_accepts_a_byte_order_mark(tmp_path: Path):
    path = tmp_path / "rules.json"
    path.write_text('{"default": "ok", "rules": []}', encoding="utf-8-sig")
    assert RuleModel.from_file(path).generate("x") == "ok"


def test_rule_model_reports_unreadable_files(tmp_path: Path):
    path = tmp_path / "rules.json"
    path.write_bytes(b'{"rules": [], "default": "\xe9"}')
    for unreadable in (path, tmp_path):
        with pytest.raises(ModelError, match="cannot read rules file"):
            RuleModel.from_file(unreadable)
