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


@dataclass(frozen=True, slots=True)
class Generation:
    """One model reply with what the provider said about it.

    ``truncated`` is true when the reply was cut off before the model finished,
    for example at the ``max_tokens`` limit. Token counts are ``None`` when the
    provider did not report them.
    """

    text: str
    stop_reason: str | None = None
    truncated: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None


#: Stop reasons that mean the reply is incomplete.
TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})
DEFAULT_MAX_TOKENS = 4096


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
        except RecursionError as exc:
            raise ModelError(f"rules file is not valid JSON: {path} (nested too deeply)") from exc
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
    A reply that stops at ``max_tokens`` is still returned, marked as truncated
    by :meth:`generate_detailed`.
    """

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if max_tokens <= 0:
            raise ModelError("max_tokens must be a positive integer")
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
        return self.generate_detailed(prompt).text

    def generate_detailed(self, prompt: str) -> Generation:
        """Like :meth:`generate`, with the stop reason and token counts of the reply."""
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
        input_tokens = _token_count(usage, "input_tokens")
        output_tokens = _token_count(usage, "output_tokens")
        with self._usage_lock:
            self.usage["requests"] += 1
            self.usage["input_tokens"] += input_tokens or 0
            self.usage["output_tokens"] += output_tokens or 0

        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            raise ModelError("the model declined to answer this request")
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        return Generation(
            text=text,
            stop_reason=stop_reason if isinstance(stop_reason, str) else None,
            truncated=stop_reason in TRUNCATED_STOP_REASONS,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _token_count(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None)
    return int(value) if isinstance(value, (int, float)) else None


def build_model(
    spec: str, system: str | None = None, max_tokens: int | None = None
) -> Model:
    """Create a model from a command line spec.

    Supported specs:

    * ``echo``
    * ``rule:<path to rules.json>``
    * ``anthropic`` or ``anthropic:<model id>``

    ``system`` and ``max_tokens`` are used by the anthropic model only.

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
        return AnthropicModel(
            model=argument or None, system=system, max_tokens=max_tokens or DEFAULT_MAX_TOKENS
        )
    raise ModelError(
        f"unknown model '{spec}' (use echo, rule:<rules.json>, anthropic or anthropic:<model id>)"
    )
