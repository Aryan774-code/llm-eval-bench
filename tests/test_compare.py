from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evalbench import __version__
from evalbench.cli import main
from evalbench.compare import ReportError, compare_reports, load_report, render_comparison

ROOT = Path(__file__).resolve().parent.parent
# Written by evalbench 0.1.0, before confidence intervals existed.
OLD_REPORT = Path(__file__).resolve().parent / "data" / "report_v0.1.0.json"


def row(
    id_: str, *, error: str | None = None, input_: str = "q", expected: str = "x", **scores: float
) -> dict[str, Any]:
    return {
        "id": id_,
        "input": input_,
        "expected": [expected],
        "output": "",
        "scores": scores,
        "latency_seconds": 0.0,
        "error": error,
    }


def report(path: Path, metrics: list[str], *rows: dict[str, Any], model: str = "m") -> Path:
    data = {"model": model, "dataset": "d.jsonl", "metrics": metrics, "results": list(rows)}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def compare(tmp_path: Path, metrics: list[str], old: list[Any], new: list[Any]):
    return compare_reports(
        load_report(report(tmp_path / "old.json", metrics, *old)),
        load_report(report(tmp_path / "new.json", metrics, *new)),
    )


def ids(items: Any) -> list[str]:
    return [item.id for item in items]


def test_examples_are_sorted_into_improved_regressed_mixed_and_unchanged(tmp_path: Path):
    result = compare(
        tmp_path,
        ["f", "g"],
        [row("up", f=0, g=1), row("down", f=1, g=1), row("both", f=0, g=1), row("same", f=1, g=1)],
        [row("up", f=1, g=1), row("down", f=1, g=0), row("both", f=1, g=0), row("same", f=1, g=1)],
    )
    assert ids(result.improved) == ["up"]
    assert ids(result.regressed) == ["down"]
    assert ids(result.mixed) == ["both"]
    assert result.unchanged == 1
    assert list(result.improved[0].scores) == ["f"]
    assert result.aggregate["f"].delta == 0.5
    assert result.aggregate["g"].delta == -0.5
    assert result.warnings() == []


def test_floating_point_noise_is_not_a_change(tmp_path: Path):
    result = compare(tmp_path, ["f"], [row("a", f=0.1 + 0.2)], [row("a", f=0.3)])
    assert result.unchanged == 1
    assert result.aggregate["f"].delta == 0.0


def test_errors_are_reported_as_errors_and_count_as_zero(tmp_path: Path):
    result = compare(
        tmp_path,
        ["f"],
        [row("broke", f=1), row("fixed", error="E: old"), row("still", error="E: 1"), row("ok", f=1)],
        [row("broke", error="E: new"), row("fixed", f=1), row("still", error="E: 2"), row("ok", f=1)],
    )
    assert [(note.id, note.error) for note in result.errors_appeared] == [("broke", "E: new")]
    assert [(note.id, note.error) for note in result.errors_disappeared] == [("fixed", "E: old")]
    assert ids(result.errors_in_both) == ["still"]
    assert result.improved == result.regressed == ()
    assert (result.aggregate["f"].old, result.aggregate["f"].new) == (0.5, 0.5)


def test_added_and_removed_examples_do_not_move_the_delta(tmp_path: Path):
    result = compare(
        tmp_path,
        ["f"],
        [row("a", f=1), row("gone", f=0)],
        [row("a", f=1), row("extra", f=0), row("bad", error="E: x")],
    )
    assert ids(result.added) == ["extra", "bad"]
    assert result.added[1].error == "E: x"
    assert ids(result.removed) == ["gone"]
    assert result.compared == 1
    assert result.aggregate["f"].delta == 0.0
    assert result.whole_reports["f"].old == 0.5
    assert result.whole_reports["f"].new == pytest.approx(1 / 3)
    text = render_comparison(result)
    assert "Note: The example sets differ." in text
    assert "so no delta is given" in text


@pytest.mark.parametrize("change", [{"input_": "other"}, {"expected": "other"}])
def test_a_reused_id_with_other_content_is_not_compared(tmp_path: Path, change: dict[str, str]):
    # Happens when ids default to line numbers and a line is inserted.
    result = compare(tmp_path, ["f"], [row("1", f=0)], [row("1", f=1, **change)])  # type: ignore[arg-type]
    assert ids(result.redefined) == ["1"]
    assert result.improved == ()
    assert result.compared == 0
    assert result.aggregate["f"].delta is None
    assert "no example in common" in render_comparison(result)


def test_only_shared_metrics_are_compared(tmp_path: Path):
    result = compare_reports(
        load_report(report(tmp_path / "a.json", ["f", "g"], row("a", f=0, g=1))),
        load_report(report(tmp_path / "b.json", ["h", "f"], row("a", f=1, h=1))),
    )
    assert result.metrics == ("f",)
    assert list(result.aggregate) == ["f"]
    assert ids(result.improved) == ["a"]
    assert result.metrics_only_in_old == ("g",)
    assert result.metrics_only_in_new == ("h",)
    assert len(result.warnings()) == 2


def test_no_shared_metric_claims_nothing_about_scores(tmp_path: Path):
    result = compare_reports(
        load_report(report(tmp_path / "a.json", ["f"], row("a", f=0), row("b", f=0))),
        load_report(report(tmp_path / "b.json", ["g"], row("a", g=1), row("b", error="E: x"))),
    )
    assert result.aggregate == {}
    assert result.unchanged == 0
    assert ids(result.errors_appeared) == ["b"]
    text = render_comparison(result)
    assert "no metric in common" in text
    assert "## Aggregate scores" not in text


def test_markdown_output_escapes_cells(tmp_path: Path):
    result = compare(tmp_path, ["f"], [row("a|b", f=0)], [row("a|b", error="E: x\ny | z")])
    assert "| a\\|b | E: x y \\| z |" in render_comparison(result)


# --- loading ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "expected a JSON object"),
        ("{}", "'metrics' must list metric names"),
        ('{"metrics": ["f"]}', "'results' must be a list"),
        ('{"metrics": ["f"], "results": [{}]}', r"results\[0\]: malformed result"),
        ('{"metrics": ["f"], "results": [5]}', r"results\[0\]: malformed result"),
        (json.dumps({"metrics": ["f"], "results": [row("a")]}), "no usable 'f' score"),
        (json.dumps({"metrics": ["f"], "results": [row("a", f=float("nan"))]}), "no usable 'f'"),
        (json.dumps({"metrics": [], "results": [row("a"), row("a")]}), "duplicate example id 'a'"),
    ],
)
def test_load_report_rejects_other_files(tmp_path: Path, content: str, message: str):
    path = tmp_path / "report.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ReportError, match=message):
        load_report(path)


def test_load_report_rejects_missing_and_unreadable_paths(tmp_path: Path):
    with pytest.raises(ReportError, match="report not found"):
        load_report(tmp_path / "missing.json")
    with pytest.raises(ReportError, match="cannot read report"):
        load_report(tmp_path)


# --- CLI --------------------------------------------------------------------


def test_cli_compares_a_report_from_before_this_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert "confidence_intervals" not in json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    code = main([
        "run",
        "--dataset", str(ROOT / "examples" / "qa_sample.jsonl"),
        "--model", f"rule:{ROOT / 'examples' / 'rules.json'}",
        "--out-dir", str(tmp_path),
    ])
    assert code == 0
    capsys.readouterr()

    assert main(["compare", str(OLD_REPORT), str(tmp_path / "report.json"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["compared_examples"] == data["unchanged"] == 8
    assert data["aggregate"]["exact_match"] == {"old": 0.375, "new": 0.375, "delta": 0.0}
    assert data["improved"] == data["regressed"] == []
    # The only warning is that the two reports come from different versions.
    assert len(data["warnings"]) == 1
    assert "different evalbench versions" in data["warnings"][0]
    assert data["old"]["evalbench_version"] is None
    assert data["new"]["evalbench_version"] == __version__


def test_cli_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    old = report(tmp_path / "old.json", ["f"], row("a", f=1), row("b", f=0.5))
    new = report(tmp_path / "new.json", ["f"], row("a", f=0), row("b", f=0.5), model="n")
    assert main(["compare", str(old), str(new)]) == 0
    out = capsys.readouterr().out
    assert "| evalbench | before 0.2.0 | before 0.2.0 |" in out
    assert "| Model     | m            | n            |" in out
    assert "| f      | 0.750 | 0.250 | -0.500 |" in out
    assert "- Regressed: 1" in out
    assert "| a   | f      | 1.000 | 0.000 | -1.000 |" in out


def test_cli_json_output_is_ascii_and_lossless(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    path = report(tmp_path / "old.json", ["f"], row("a", error="E: caf\u00e9 \ud83d"))
    assert main(["compare", str(path), str(path), "--json"]) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert json.loads(out)["errors_in_both"] == [{"id": "a", "error": "E: caf\u00e9 \ud83d"}]


def test_cli_reports_an_unreadable_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["compare", str(OLD_REPORT), str(tmp_path / "missing.json")]) == 2
    captured = capsys.readouterr()
    assert "error: report not found" in captured.err
    assert captured.out == ""
