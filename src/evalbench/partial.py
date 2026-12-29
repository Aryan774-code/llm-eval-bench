"""Partial results: one JSON line per finished example, written during a run.

``results.jsonl`` in the output folder starts with a header line that says
which model produced the outputs, followed by one result per line in the order
the examples finished. Every line is flushed as it is written, so a run that is
interrupted or killed leaves the results it had so far, and
``evalbench run --resume`` can pick them up.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

from evalbench import __version__
from evalbench.runner import ExampleResult, generation_failed

RESULTS_FILE = "results.jsonl"
_HEADER_KEY = "evalbench_results"
_FORMAT = 1


class PartialResultsError(ValueError):
    """Raised when a partial results file cannot be used to resume a run."""


def _dump(record: dict[str, Any]) -> str:
    # ASCII output survives any console or file encoding, lone surrogates included.
    return json.dumps(record, ensure_ascii=True) + "\n"


def run_settings(
    model: str, system: str | None, max_tokens: int | None, command: str | None = None
) -> dict[str, Any]:
    """The settings that decide what a model outputs. A resumed run must match them.

    ``command`` is the fingerprint of a command model's configuration.
    """
    return {"model": model, "system": system, "max_tokens": max_tokens, "command": command}


def load_partial(path: Path, settings: dict[str, Any]) -> dict[str, ExampleResult]:
    """Read the finished examples of an earlier run, keyed by id.

    Examples whose model call failed are left out, so a resumed run tries them
    again. An example whose scoring failed is kept: its output is there and
    only needs to be scored again. A last line that was cut off mid-write is
    ignored. A missing file is an empty result, not an error.

    Raises:
        PartialResultsError: if the file is not a results file, was written
            with different ``settings``, or has a damaged line that is not
            the last one.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise PartialResultsError(f"cannot read {path}: {exc}") from exc
    lines = [line for line in lines if line.strip()]
    if not lines:
        return {}
    records: list[Any] = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(json.loads(line))
        except (ValueError, RecursionError) as exc:
            if number == len(lines):
                break  # the write that was interrupted
            raise PartialResultsError(f"{path}:{number}: not valid JSON") from exc
    if not records:
        return {}
    header = records[0]
    if not isinstance(header, dict) or header.get(_HEADER_KEY) != _FORMAT:
        raise PartialResultsError(f"{path}: not an evalbench results file")
    for key, wanted in settings.items():
        if header.get(key) != wanted:
            raise PartialResultsError(
                f"{path}: cannot resume, it was written with {key} = "
                f"{json.dumps(header.get(key))} and this run uses {json.dumps(wanted)}. "
                "Use the same settings, another --out-dir, or drop --resume."
            )
    results: dict[str, ExampleResult] = {}
    for number, record in enumerate(records[1:], start=2):
        try:
            result = ExampleResult.from_dict(record)
        except ValueError as exc:
            raise PartialResultsError(f"{path}:{number}: {exc}") from exc
        if generation_failed(result):
            results.pop(result.id, None)
        else:
            results[result.id] = result
    return results


class PartialWriter:
    """Appends results to ``results.jsonl``, one flushed line per example.

    Opening the writer replaces the file with the header and the results in
    ``keep`` (those carried over by ``--resume``), so the file never mixes
    outputs made with different settings. Use it as a context manager.
    """

    def __init__(
        self, path: Path, settings: dict[str, Any], keep: tuple[ExampleResult, ...] = ()
    ) -> None:
        self.path = path
        header = {_HEADER_KEY: _FORMAT, "evalbench_version": __version__, **settings}
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(_dump(header))
            for result in keep:
                handle.write(_dump(result.to_dict()))
        os.replace(temporary, path)
        self._handle: IO[str] | None = path.open("a", encoding="utf-8", newline="\n")

    def write(self, result: ExampleResult) -> None:
        """Append one result and flush it to disk."""
        if self._handle is None:
            raise ValueError("the results file is closed")
        self._handle.write(_dump(result.to_dict()))
        self._handle.flush()

    def close(self) -> None:
        """Close the file. Safe to call twice."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
