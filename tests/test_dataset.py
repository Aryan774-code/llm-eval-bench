import json
from pathlib import Path

import pytest

from evalbench.dataset import DatasetError, Example, load_jsonl

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "qa_sample.jsonl"


def write_lines(path: Path, *records: object) -> Path:
    lines = [record if isinstance(record, str) else json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_loads_string_and_list_references(tmp_path: Path):
    path = write_lines(
        tmp_path / "data.jsonl",
        {"id": "a", "input": "q1", "expected": "x"},
        {"id": "b", "input": "q2", "expected": ["y", "z"]},
    )
    assert load_jsonl(path) == [
        Example(id="a", input="q1", expected=("x",)),
        Example(id="b", input="q2", expected=("y", "z")),
    ]


def test_missing_id_defaults_to_line_number_and_blank_lines_are_skipped(tmp_path: Path):
    path = write_lines(
        tmp_path / "data.jsonl",
        {"input": "q1", "expected": "x"},
        "",
        {"input": "q2", "expected": "y"},
    )
    assert [example.id for example in load_jsonl(path)] == ["1", "3"]


def test_extra_fields_are_kept_as_metadata(tmp_path: Path):
    path = write_lines(tmp_path / "data.jsonl", {"input": "q", "expected": "x", "topic": "geo"})
    assert load_jsonl(path)[0].metadata == {"topic": "geo"}


def test_limit_keeps_the_first_examples(tmp_path: Path):
    path = write_lines(
        tmp_path / "data.jsonl", *({"input": f"q{n}", "expected": "x"} for n in range(5))
    )
    assert [example.input for example in load_jsonl(path, limit=2)] == ["q0", "q1"]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ("{not json", "data.jsonl:1: invalid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ({"expected": "x"}, "missing required field 'input'"),
        ({"input": "q"}, "missing required field 'expected'"),
        ({"input": 5, "expected": "x"}, "'input' must be a string"),
        ({"input": "q", "expected": 5}, "'expected' must be a string"),
        ({"input": "q", "expected": []}, "'expected' must be a string"),
        ({"input": "q", "expected": ["x", 1]}, "'expected' must be a string"),
    ],
)
def test_invalid_records_are_rejected_with_location(tmp_path: Path, record: object, message: str):
    path = write_lines(tmp_path / "data.jsonl", record)
    with pytest.raises(DatasetError, match=message):
        load_jsonl(path)


def test_duplicate_ids_are_rejected(tmp_path: Path):
    path = write_lines(
        tmp_path / "data.jsonl",
        {"id": "same", "input": "q1", "expected": "x"},
        {"id": "same", "input": "q2", "expected": "y"},
    )
    with pytest.raises(DatasetError, match="data.jsonl:2: duplicate id 'same'"):
        load_jsonl(path)


def test_empty_dataset_is_rejected(tmp_path: Path):
    path = tmp_path / "data.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no examples"):
        load_jsonl(path)


def test_missing_file_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "missing.jsonl")


def test_shipped_sample_dataset_is_valid():
    examples = load_jsonl(SAMPLE)
    assert len(examples) == 8
    assert examples[3].expected == ("100", "100 degrees Celsius")


def test_byte_order_mark_is_ignored(tmp_path: Path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"input": "q", "expected": "x"}\n', encoding="utf-8-sig")
    assert load_jsonl(path) == [Example(id="1", input="q", expected=("x",))]


def test_null_id_defaults_to_line_number(tmp_path: Path):
    record = {"id": None, "input": "q", "expected": "x"}
    path = write_lines(tmp_path / "data.jsonl", record, record)
    assert [example.id for example in load_jsonl(path)] == ["1", "2"]


def test_text_that_is_not_utf8_is_rejected(tmp_path: Path):
    path = tmp_path / "data.jsonl"
    path.write_bytes('{"input": "caf\u00e9", "expected": "x"}\n'.encode("latin-1"))
    with pytest.raises(DatasetError, match="data.jsonl: not valid UTF-8"):
        load_jsonl(path)
