"""Loading evaluation datasets from JSON Lines files.

Each non-empty line is one JSON object::

    {"id": "q1", "input": "What is 2 + 2?", "expected": "4"}

``input`` and ``expected`` are required. ``expected`` is a string or a list of
acceptable strings. ``id`` is optional and defaults to the 1-based line number;
a null ``id`` counts as missing.
Any other keys are kept in ``metadata``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when a dataset file cannot be parsed or fails validation."""


@dataclass(frozen=True, slots=True)
class Example:
    """One evaluation item: a prompt and its acceptable reference answers."""

    id: str
    input: str
    expected: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    #: 1-based line of the dataset file the example came from, if it came from one.
    line_number: int | None = field(default=None, compare=False)


def _parse_expected(value: Any, where: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise DatasetError(f"{where}: 'expected' must be a string or a non-empty list of strings")


def parse_example(record: Any, line_number: int, where: str) -> Example:
    """Validate one decoded JSON record and convert it to an :class:`Example`."""
    if not isinstance(record, dict):
        raise DatasetError(f"{where}: each line must be a JSON object")
    for key in ("input", "expected"):
        if key not in record:
            raise DatasetError(f"{where}: missing required field '{key}'")
    if not isinstance(record["input"], str):
        raise DatasetError(f"{where}: 'input' must be a string")
    metadata = {
        key: value for key, value in record.items() if key not in {"id", "input", "expected"}
    }
    example_id = record.get("id")
    return Example(
        id=str(line_number if example_id is None else example_id),
        input=record["input"],
        expected=_parse_expected(record["expected"], where),
        metadata=metadata,
        line_number=line_number,
    )


def load_jsonl(path: Path, limit: int | None = None) -> list[Example]:
    """Read a JSONL dataset, optionally keeping only the first ``limit`` examples.

    Blank lines and a leading UTF-8 byte order mark are ignored.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        DatasetError: on text that is not UTF-8, invalid JSON, a malformed
            record, duplicate ids or an empty dataset. Messages include the
            file name and, where one line is at fault, its number.
    """
    try:
        return _read_examples(path, limit)
    except UnicodeDecodeError as exc:
        raise DatasetError(f"{path.name}: not valid UTF-8 ({exc.reason})") from exc


def _read_examples(path: Path, limit: int | None) -> list[Example]:
    examples: list[Example] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{where}: invalid JSON ({exc.msg})") from exc
            except RecursionError as exc:
                raise DatasetError(f"{where}: invalid JSON (nested too deeply)") from exc
            example = parse_example(record, line_number, where)
            if example.id in seen:
                raise DatasetError(f"{where}: duplicate id '{example.id}'")
            seen.add(example.id)
            examples.append(example)
            if limit is not None and len(examples) >= limit:
                break
    if not examples:
        raise DatasetError(f"{path.name}: dataset contains no examples")
    return examples
