"""Models under evaluation, behind a small ``Model`` protocol.

* :class:`EchoModel` returns its input. A baseline that needs nothing.
* :class:`RuleModel` answers from a list of regex rules. Useful for testing a
  dataset and the harness itself without any network access.
* :class:`AnthropicModel` is an optional thin adapter over the official
  ``anthropic`` SDK Messages API. The SDK is only imported when it is used.
* :class:`CommandModel` runs a configured command once per example and takes
  its standard output, or one field of its JSON output, as the answer.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from evalbench.program import Program, ProgramStoppedError

DEFAULT_MODEL = "claude-sonnet-5-6"
MODEL_ENV_VAR = "EVALBENCH_MODEL"
API_KEY_ENV_VAR = "ANTHROPIC_API_KEY"
BASE_URL_ENV_VAR = "ANTHROPIC_BASE_URL"


class ModelError(RuntimeError):
    """Raised when a model cannot be built or cannot produce an output.

    The token counts are set when the provider reported them for a request that
    gave no output, such as a refusal.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None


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

    Requests go to ``base_url`` if it is given, then to the address in the
    ``ANTHROPIC_BASE_URL`` environment variable, then to the SDK's default.
    The key is sent to that one address only.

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
        base_url: str | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ModelError("max_tokens must be a positive integer")
        self.model = model or os.environ.get(MODEL_ENV_VAR) or DEFAULT_MODEL
        self.name = f"anthropic:{self.model}"
        self.system = system
        self.max_tokens = max_tokens
        self.usage: dict[str, int] = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        self._usage_lock = threading.Lock()
        self._client = client if client is not None else create_sdk_client(base_url)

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
            refused = ModelError("the model declined to answer this request")
            refused.input_tokens, refused.output_tokens = input_tokens, output_tokens
            raise refused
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


def resolve_base_url(base_url: str | None = None) -> str | None:
    """The address Claude requests go to: the argument, then ``ANTHROPIC_BASE_URL``.

    ``None`` means the SDK's own default.

    Raises:
        ModelError: if the address is not an ``http://`` or ``https://`` URL.
    """
    chosen = (base_url or "").strip() or (os.environ.get(BASE_URL_ENV_VAR) or "").strip()
    if not chosen:
        return None
    if not chosen.startswith(("http://", "https://")):
        raise ModelError(
            "the base URL must start with http:// or https:// "
            f"(from --base-url or {BASE_URL_ENV_VAR})"
        )
    return chosen


def create_sdk_client(base_url: str | None = None, what: str = "the anthropic model") -> Any:
    """Build the official SDK's client with the key from ``ANTHROPIC_API_KEY``.

    Raises:
        ModelError: if the key is missing, the base URL is unusable or the
            ``anthropic`` package is not installed.
    """
    api_key = os.environ.get(API_KEY_ENV_VAR)
    if not api_key:
        raise ModelError(f"{API_KEY_ENV_VAR} is not set; it is required for {what}")
    address = resolve_base_url(base_url)
    try:
        import anthropic
    except ImportError as exc:
        raise ModelError(
            "the 'anthropic' package is not installed; install evalbench with its "
            '[anthropic] extra (from a clone: pip install -e ".[anthropic]"), '
            "or run: pip install anthropic"
        ) from exc
    if address is None:
        return anthropic.Anthropic(api_key=api_key)
    return anthropic.Anthropic(api_key=api_key, base_url=address)


def _token_count(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None)
    return int(value) if isinstance(value, (int, float)) else None


INPUT_PLACEHOLDER = "{input}"
DEFAULT_COMMAND_TIMEOUT = 60.0
#: Most characters of a failed command's standard error that are kept in an error.
_STDERR_TAIL = 300
_ERROR_FILENAME_EXCED_RANGE = 206  # Windows: a command line over 32,767 characters
_COMMAND_KEYS = frozenset(
    {"name", "argv", "input", "timeout_seconds", "json_path", "cwd", "env", "ok_exit_codes"}
)


def _json_path(value: Any, source: str) -> tuple[tuple[str, ...], ...]:
    """Parse ``json_path``: one dotted path or a list of them, tried in order."""
    paths = [value] if isinstance(value, str) else value
    if isinstance(paths, tuple):
        paths = list(paths)
    if (
        not isinstance(paths, list)
        or not paths
        or not all(isinstance(path, str) and path.strip() for path in paths)
    ):
        raise ModelError(
            f"{source}: 'json_path' must be a dotted path such as \"answer\" or "
            '"result.items.0.text", or a list of such paths'
        )
    return tuple(tuple(path.strip().split(".")) for path in paths)


def _follow(data: Any, path: Sequence[str]) -> Any:
    """The value at ``path`` in parsed JSON. Raises ``LookupError`` if it is not there."""
    for step in path:
        if isinstance(data, dict):
            if step not in data:
                raise LookupError(step)
            data = data[step]
        elif isinstance(data, list):
            if not step.isdecimal() or int(step) >= len(data):
                raise LookupError(step)
            data = data[int(step)]
        else:
            raise LookupError(step)
    return data


def _as_answer(value: Any) -> str:
    """Turn the JSON value at ``json_path`` into the answer text.

    Raises:
        ValueError: for an object, ``null`` or a list that holds anything but strings.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)):
        return json.dumps(value)
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return "\n".join(value)
    raise ValueError("it is not a string, a number or a list of strings")


def _is_batch_file(program: str) -> bool:
    """Whether Windows would hand ``program``, the file that is started, to ``cmd.exe``."""
    # Windows ignores dots and spaces at the end of a file name.
    return os.name == "nt" and program.lower().rstrip(". ").endswith((".bat", ".cmd"))


class CommandModel:
    """Runs a command once per example and reads the answer from its output.

    The command is an argument list and is started without a shell. The
    question replaces ``{input}`` inside the arguments, or is written to the
    command's standard input (``input_mode="stdin"``). The answer is the
    command's standard output with surrounding whitespace removed, or, with
    ``json_path``, one value of its JSON output.

    On Windows a ``.bat`` or ``.cmd`` file is run by ``cmd.exe``, which reads
    its arguments as a command line. Such a program is refused unless the
    question goes to standard input.

    A command that exits with a code outside ``ok_exit_codes``, runs longer
    than ``timeout_seconds``, prints text that is not UTF-8, or prints JSON
    that lacks the path raises :class:`ModelError`, which the runner records
    as the error of that example. At the time limit the command is ended
    together with the processes it started.
    """

    def __init__(
        self,
        argv: Sequence[str],
        *,
        name: str = "command",
        input_mode: str = "argument",
        timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT,
        json_path: str | Sequence[str] | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        ok_exit_codes: Sequence[int] = (0,),
        source: str = "command model",
    ) -> None:
        if (
            isinstance(argv, str)
            or not argv
            or not all(isinstance(argument, str) for argument in argv)
            or not argv[0]
        ):
            raise ModelError(
                f"{source}: 'argv' must be a non-empty list of strings (the program, "
                "then its arguments); a single command line string is not accepted"
            )
        if input_mode not in ("argument", "stdin"):
            raise ModelError(f"{source}: 'input' must be \"argument\" or \"stdin\"")
        has_placeholder = any(INPUT_PLACEHOLDER in argument for argument in argv[1:])
        if input_mode == "argument" and not has_placeholder:
            raise ModelError(
                f"{source}: no argument contains {INPUT_PLACEHOLDER}; add it where the "
                'question belongs, or set "input": "stdin"'
            )
        if input_mode == "stdin" and has_placeholder:
            raise ModelError(
                f'{source}: {INPUT_PLACEHOLDER} is in an argument although "input" is "stdin"'
            )
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 86400
        ):
            raise ModelError(f"{source}: 'timeout_seconds' must be a number above 0, at most 86400")
        codes = list(ok_exit_codes) if isinstance(ok_exit_codes, (list, tuple)) else None
        if not codes or not all(isinstance(c, int) and not isinstance(c, bool) for c in codes):
            raise ModelError(f"{source}: 'ok_exit_codes' must be a non-empty list of integers")
        if env is not None and (
            not isinstance(env, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
        ):
            raise ModelError(f"{source}: 'env' must map variable names to strings")
        if cwd is not None and not cwd.is_dir():
            raise ModelError(f"{source}: 'cwd' is not a folder: {cwd}")
        self.name = f"command:{name}"
        self.input_mode = input_mode
        self.timeout_seconds = float(timeout_seconds)
        self.json_paths = None if json_path is None else _json_path(json_path, source)
        self.cwd = cwd
        self.ok_exit_codes = frozenset(codes)
        self._env = dict(env) if env else None
        self.program = argv[0]
        self.argv = (self._find_program(argv[0], source), *argv[1:])
        if input_mode == "argument" and _is_batch_file(self.argv[0]):
            raise ModelError(
                f"{source}: '{argv[0]}' is the batch file {self.argv[0]}. Windows runs batch "
                "files with cmd.exe, which would read a question that holds & or | as a "
                'command; set "input": "stdin", or start the .exe or "python -m ..." instead'
            )
        self._lock = threading.Lock()
        self._running: set[Program] = set()
        # What decides the outputs, for --resume. Values of 'env' can be secrets,
        # so only their names take part.
        self.fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "argv": list(argv),
                    "input": input_mode,
                    "json_path": json_path,
                    "cwd": None if cwd is None else str(cwd),
                    "env": sorted(env) if env else [],
                    "ok_exit_codes": sorted(self.ok_exit_codes),
                },
                sort_keys=True,
                default=list,
            ).encode("utf-8")
        ).hexdigest()[:16]

    def _find_program(self, program: str, source: str) -> str:
        search_path = None
        if self._env and "PATH" in self._env:
            search_path = self._env["PATH"]
        candidate = program
        has_folder = os.sep in program or "/" in program
        if self.cwd is not None and has_folder and not os.path.isabs(program):
            candidate = str(self.cwd / program)
        found = shutil.which(candidate, path=search_path)
        if found is None:
            raise ModelError(
                f"{source}: the program '{program}' was not found"
                + ("" if has_folder else " on PATH")
                + "; install it or give its full path as the first item of 'argv'"
            )
        return found

    @classmethod
    def from_file(cls, path: Path) -> CommandModel:
        """Load a command model from a JSON configuration file.

        Keys: ``argv`` (required), ``name``, ``input``, ``timeout_seconds``,
        ``json_path``, ``cwd``, ``env`` and ``ok_exit_codes``. A relative
        ``cwd`` is read from the folder of the configuration file.

        Raises:
            ModelError: if the file cannot be read, is not valid JSON, has an
                unknown key or a value of the wrong kind, or names a program
                that is not installed.
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError as exc:
            raise ModelError(f"command configuration not found: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelError(f"cannot read command configuration: {path} ({exc})") from exc
        except json.JSONDecodeError as exc:
            raise ModelError(
                f"command configuration is not valid JSON: {path} ({exc.msg})"
            ) from exc
        except RecursionError as exc:
            raise ModelError(
                f"command configuration is not valid JSON: {path} (nested too deeply)"
            ) from exc
        if not isinstance(data, dict):
            raise ModelError(f"{path}: the command configuration must be a JSON object")
        unknown = sorted(set(data) - _COMMAND_KEYS)
        if unknown:
            raise ModelError(
                f"{path}: unknown key {unknown[0]!r} (known keys: {', '.join(sorted(_COMMAND_KEYS))})"
            )
        if "argv" not in data:
            raise ModelError(f"{path}: 'argv' is required")
        name = data.get("name", path.stem)
        if not isinstance(name, str) or not name.strip():
            raise ModelError(f"{path}: 'name' must be a non-empty string")
        cwd = data.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise ModelError(f"{path}: 'cwd' must be a string")
        return cls(
            data["argv"],
            name=" ".join(name.split()),
            input_mode=data.get("input", "argument"),
            timeout_seconds=data.get("timeout_seconds", DEFAULT_COMMAND_TIMEOUT),
            json_path=data.get("json_path"),
            cwd=None if cwd is None else (path.parent / cwd).resolve(),
            env=data.get("env"),
            ok_exit_codes=data.get("ok_exit_codes", [0]),
            source=str(path),
        )

    def stop(self) -> None:
        """End the programs that are running now, with everything they started.

        Their :meth:`generate` raises :class:`ModelError`. The model can be used
        again afterwards. ``run_eval`` calls this when it is interrupted.
        """
        with self._lock:
            running = list(self._running)
        for program in running:
            program.stop()

    def generate(self, prompt: str) -> str:
        """Run the command for ``prompt`` and return its answer."""
        if "\x00" in prompt:
            raise ModelError("the input contains a NUL character, which a command cannot be given")
        if self.input_mode == "argument":
            arguments = [self.argv[0]] + [
                argument.replace(INPUT_PLACEHOLDER, prompt) for argument in self.argv[1:]
            ]
            stdin: bytes | None = None
        else:
            arguments = list(self.argv)
            stdin = prompt.encode("utf-8", errors="surrogatepass")
        environment = None if self._env is None else {**os.environ, **self._env}
        program = Program()
        with self._lock:
            self._running.add(program)
        try:
            finished = program.run(
                arguments,
                stdin=stdin,
                timeout=self.timeout_seconds,
                cwd=self.cwd,
                env=environment,
            )
        except ProgramStoppedError:
            raise ModelError(
                f"'{self.program}' was stopped because the run was interrupted"
            ) from None
        except subprocess.TimeoutExpired:
            raise ModelError(
                f"'{self.program}' did not finish within {self.timeout_seconds:g} s and was stopped"
            ) from None
        except (OSError, ValueError) as exc:
            if self.input_mode == "argument" and _is_too_long(exc):
                raise ModelError(
                    f"the input is too long for the command line of '{self.program}' "
                    f"({len(prompt)} characters); set \"input\": \"stdin\" in the configuration "
                    "if the program can read it from standard input"
                ) from exc
            # ValueError: an argument the system cannot pass. The arguments are
            # not printed: they hold the input.
            raise ModelError(f"'{self.program}' could not be started ({type(exc).__name__})") from exc
        finally:
            with self._lock:
                self._running.discard(program)
        if finished.returncode not in self.ok_exit_codes:
            tail = finished.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
            raise ModelError(
                f"'{self.program}' exited with code {finished.returncode}"
                + (f": {' '.join(tail.split())}" if tail else "")
            )
        try:
            output = finished.stdout.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ModelError(f"the output of '{self.program}' is not valid UTF-8") from None
        if self.json_paths is None:
            return output.strip()
        try:
            data = json.loads(output)
        except (ValueError, RecursionError):
            raise ModelError(f"the output of '{self.program}' is not valid JSON") from None
        for path in self.json_paths:
            try:
                value = _follow(data, path)
            except LookupError:
                continue
            try:
                return _as_answer(value).strip()
            except ValueError as exc:
                raise ModelError(
                    f"'{'.'.join(path)}' in the JSON output of '{self.program}' "
                    f"cannot be used as an answer: {exc}"
                ) from None
        wanted = " or ".join(f"'{'.'.join(path)}'" for path in self.json_paths)
        raise ModelError(f"the JSON output of '{self.program}' has no {wanted}")


def _is_too_long(error: Exception) -> bool:
    """True if a program was not started because its arguments are too long.

    Windows reports that as a file that was not found, with a number of its own.
    """
    return getattr(error, "errno", None) == errno.E2BIG or (
        getattr(error, "winerror", None) == _ERROR_FILENAME_EXCED_RANGE
    )


def build_model(
    spec: str,
    system: str | None = None,
    max_tokens: int | None = None,
    base_url: str | None = None,
) -> Model:
    """Create a model from a command line spec.

    Supported specs:

    * ``echo``
    * ``rule:<path to rules.json>``
    * ``anthropic`` or ``anthropic:<model id>``
    * ``command:<path to command.json>``

    ``system``, ``max_tokens`` and ``base_url`` are used by the anthropic model only.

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
            model=argument or None,
            system=system,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
            base_url=base_url,
        )
    if kind == "command":
        if not argument:
            raise ModelError(
                "the command model needs a configuration file: command:<path to command.json>"
            )
        return CommandModel.from_file(Path(argument))
    raise ModelError(
        f"unknown model '{spec}' (use echo, rule:<rules.json>, anthropic, "
        "anthropic:<model id> or command:<command.json>)"
    )
