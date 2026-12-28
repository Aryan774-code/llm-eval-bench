"""Models under evaluation, behind a small ``Model`` protocol.

* :class:`EchoModel` returns its input. A baseline that needs nothing.
* :class:`RuleModel` answers from a list of regex rules. Useful for testing a
  dataset and the harness itself without any network access.
* :class:`AnthropicModel` is an optional thin adapter over the official
  ``anthropic`` SDK Messages API. The SDK is only imported when it is used.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

DEFAULT_MODEL = "claude-sonnet-5-6"
MODEL_ENV_VAR = "EVALBENCH_MODEL"
API_KEY_ENV_VAR = "ANTHROPIC_API_KEY"


class ModelError(RuntimeError):
    """Raised when a model cannot be built or cannot produce an output."""


@runtime_checkable
class Model(Protocol):
    """Anything that maps a prompt string to an output string.

    ``generate`` may be called from several threads at once.
    """

    name: str

    def generate(self, prompt: str) -> str:
        """Return the model's output for ``prompt``."""
        ...


class EchoModel:
    """Returns the prompt unchanged."""

    name = "echo"

    def generate(self, prompt: str) -> str:
        """Return ``prompt`` as the output."""
        return prompt


@dataclass(frozen=True, slots=True)
class Rule:
    """A compiled pattern and the response to give when it matches."""

    pattern: re.Pattern[str]
    response: str


class RuleModel:
    """Answers with the response of the first rule whose pattern matches.

    Patterns are case-insensitive regular expressions searched anywhere in the
    prompt. The response may use ``re`` group references such as ``\\1``. If no
    rule matches, ``default`` is returned.
    """

    name = "rule"

    def __init__(self, rules: Sequence[tuple[str, str]], default: str = "") -> None:
        compiled: list[Rule] = []
        for pattern, response in rules:
            try:
                compiled.append(Rule(re.compile(pattern, re.IGNORECASE | re.DOTALL), response))
            except re.error as exc:
                raise ModelError(f"invalid rule pattern {pattern!r}: {exc}") from exc
        self.rules = compiled
        self.default = default

    @classmethod
    def from_file(cls, path: Path) -> RuleModel:
        """Load rules from a JSON file.

        Expected shape::

            {"default": "I don't know.",
             "rules": [{"pattern": "capital of france", "response": "Paris"}]}

        Raises:
            ModelError: if the file is missing or unreadable, is not valid JSON
                or has the wrong shape.
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError as exc:
            raise ModelError(f"rules file not found: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelError(f"cannot read rules file: {path} ({exc})") from exc
        except json.JSONDecodeError as exc:
            raise ModelError(f"rules file is not valid JSON: {path} ({exc.msg})") from exc
        try:
            rules = [(str(item["pattern"]), str(item["response"])) for item in data["rules"]]
            default = str(data.get("default", ""))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ModelError(
                f"rules file must look like "
                f'{{"rules": [{{"pattern": ..., "response": ...}}]}}: {path}'
            ) from exc
        return cls(rules, default=default)

    def generate(self, prompt: str) -> str:
        """Return the response of the first matching rule, or the default."""
        for rule in self.rules:
            match = rule.pattern.search(prompt)
            if match:
                return match.expand(rule.response)
        return self.default


class AnthropicModel:
    """Thin adapter over ``anthropic.Anthropic().messages.create``.

    The model id comes from the ``model`` argument, then the ``EVALBENCH_MODEL``
    environment variable, then :data:`DEFAULT_MODEL`. When no ``client`` is
    injected, the API key is read from ``ANTHROPIC_API_KEY`` and passed to the
    SDK explicitly; a missing key is an error rather than a silent fallback.

    Token usage reported by the API is summed across calls in :attr:`usage`.
    """

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model or os.environ.get(MODEL_ENV_VAR) or DEFAULT_MODEL
        self.name = f"anthropic:{self.model}"
        self.system = system
        self.max_tokens = max_tokens
        self.usage: dict[str, int] = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        self._usage_lock = threading.Lock()
        self._client = client if client is not None else self._create_sdk_client()

    @staticmethod
    def _create_sdk_client() -> Any:
        api_key = os.environ.get(API_KEY_ENV_VAR)
        if not api_key:
            raise ModelError(f"{API_KEY_ENV_VAR} is not set; it is required for the anthropic model")
        try:
            import anthropic
        except ImportError as exc:
            raise ModelError(
                "the 'anthropic' package is not installed; "
                'install it with: pip install "llm-eval-bench[anthropic]"'
            ) from exc
        return anthropic.Anthropic(api_key=api_key)

    def generate(self, prompt: str) -> str:
        """Send ``prompt`` as a single user message and return the text reply."""
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.system:
            request["system"] = self.system
        try:
            response = self._client.messages.create(**request)
        except Exception as exc:  # the SDK's error types are only known when it is installed
            raise ModelError(f"Anthropic request failed: {type(exc).__name__}: {exc}") from exc

        usage = getattr(response, "usage", None)
        with self._usage_lock:
            self.usage["requests"] += 1
            if usage is not None:
                self.usage["input_tokens"] += int(getattr(usage, "input_tokens", 0) or 0)
                self.usage["output_tokens"] += int(getattr(usage, "output_tokens", 0) or 0)

        if getattr(response, "stop_reason", None) == "refusal":
            raise ModelError("the model declined to answer this request")
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()


def build_model(spec: str, system: str | None = None) -> Model:
    """Create a model from a command line spec.

    Supported specs:

    * ``echo``
    * ``rule:<path to rules.json>``
    * ``anthropic`` or ``anthropic:<model id>``

    Raises:
        ModelError: if the spec is not recognised or the model cannot be built.
    """
    kind, _, argument = spec.partition(":")
    if kind == "echo" and not argument:
        return EchoModel()
    if kind == "rule":
        if not argument:
            raise ModelError("the rule model needs a rules file: rule:<path to rules.json>")
        return RuleModel.from_file(Path(argument))
    if kind == "anthropic":
        return AnthropicModel(model=argument or None, system=system)
    raise ModelError(
        f"unknown model '{spec}' (use echo, rule:<rules.json>, anthropic or anthropic:<model id>)"
    )
