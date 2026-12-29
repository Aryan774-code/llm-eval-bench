"""Property-based tests (hypothesis) for the pure functions.

Each property is checked on generated inputs. The inputs that once broke a
property are written out as ordinary tests at the end of the file.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from evalbench import metrics
from evalbench.bootstrap import bootstrap_means
from evalbench.compare import compare_reports, load_report
from evalbench.dataset import DatasetError, Example, load_jsonl, parse_example
from evalbench.gate import ThresholdError, parse_thresholds
from evalbench.metrics import (
    MAX_PATTERN_LENGTH,
    MetricError,
    compile_pattern,
    contains,
    exact_match,
    lcs_length,
    normalize,
    regex_match,
    rouge_l,
    token_f1,
)
from evalbench.partial import PartialWriter, load_partial, run_settings
from evalbench.report import render_markdown, table_cell, write_reports
from evalbench.rescore import load_run
from evalbench.runner import ExampleResult, summarise

TEXT_METRICS = [exact_match, contains, token_f1, rouge_l]
ARTICLES = {"a", "an", "the"}

# Any text at all, lone surrogates included: a dataset can hold "\ud83d".
any_text = st.text(st.characters(exclude_categories=()), max_size=40)
# Text that looks like answers: words, digits, articles, punctuation, odd Unicode.
answer_text = st.lists(
    st.one_of(
        st.sampled_from(
            ["a", "an", "the", "A", "The", "paris", "Paris", "U.S.A.", "3.14", ".5", "-5",
             "1,000", "\u22125", "\u00bd", "%", "caf\u00e9", "cafe\u0301", "\u200b", "x", "42"]
        ),
        st.text(max_size=6),
    ),
    max_size=8,
).map(" ".join)
texts = st.one_of(any_text, answer_text)
words = st.lists(st.sampled_from(["red", "blue", "green", "one", "two", "x", "y"]), max_size=7)


@pytest.fixture(autouse=True)
def no_helper_process():
    """Match in-process here; the helper has its own tests and one property below."""
    metrics.set_regex_timeout(0)
    yield
    metrics.set_regex_timeout(metrics.DEFAULT_REGEX_TIMEOUT)


# --- metrics -----------------------------------------------------------------


@pytest.mark.parametrize("metric", TEXT_METRICS)
@given(prediction=texts, reference=texts)
def test_a_score_is_between_zero_and_one(metric: metrics.Metric, prediction: str, reference: str):
    assert 0.0 <= metric(prediction, reference) <= 1.0


@pytest.mark.parametrize("metric", [exact_match, token_f1, rouge_l])
@given(text=texts)
def test_identical_texts_score_one(metric: metrics.Metric, text: str):
    assert metric(text, text) == 1.0


@given(text=texts)
def test_contains_finds_a_text_in_itself_unless_nothing_is_left_of_it(text: str):
    visible = any(not char.isspace() for char in metrics._fold(text))
    assert contains(text, text) == (1.0 if visible else 0.0)


@given(text=st.text(st.characters(exclude_categories=()), max_size=30))
def test_regex_match_finds_an_escaped_text_in_itself(text: str):
    assume(len(re.escape(text)) <= MAX_PATTERN_LENGTH)
    assert regex_match(text, re.escape(text)) == 1.0
    assert regex_match("before " + text + " after", re.escape(text)) == 1.0


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::DeprecationWarning")
@given(prediction=texts, pattern=st.text(max_size=20))
def test_regex_match_gives_zero_or_one_or_a_metric_error(prediction: str, pattern: str):
    try:
        assert regex_match(prediction, pattern) in (0.0, 1.0)
    except MetricError:
        pass


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::DeprecationWarning")
@given(pattern=st.one_of(st.text(max_size=30), st.from_regex(r"[()\[\]{}|?*+\\a-c0-9,:=!<>^$.PiLaux-]{0,25}")))
def test_compile_pattern_raises_nothing_but_metric_error(pattern: str):
    try:
        compile_pattern(pattern)
    except MetricError:
        pass


@pytest.mark.parametrize("metric", [exact_match, token_f1, rouge_l])
@given(first=texts, second=texts)
def test_metrics_are_symmetric_when_both_texts_keep_a_token(
    metric: metrics.Metric, first: str, second: str
):
    """F1 and ROUGE-L with beta = 1 do not care which text is the reference.

    The exception is a text that normalises to nothing (see the test of "%"
    below): the reference then decides how both are tokenised.
    """
    assume(normalize(first) and normalize(second))
    assert metric(first, second) == pytest.approx(metric(second, first), abs=1e-12)


@given(prediction=texts, reference=texts)
def test_rouge_l_never_exceeds_token_f1(prediction: str, reference: str):
    """A common subsequence is also a common bag of tokens, never the other way."""
    assert rouge_l(prediction, reference) <= token_f1(prediction, reference) + 1e-12


@given(text=texts)
def test_exact_match_implies_full_marks_everywhere(text: str):
    for variant in (text, text.upper(), text + ".", "  " + text + "\n", "The " + text, text[::-1]):
        if exact_match(variant, text) == 1.0:
            assert token_f1(variant, text) == 1.0
            assert rouge_l(variant, text) == 1.0


def slow_overlap(first: list[str], second: list[str]) -> int:
    """Multiset overlap by crossing tokens off one at a time."""
    left = list(second)
    count = 0
    for token in first:
        if token in left:
            left.remove(token)
            count += 1
    return count


def slow_lcs(first: tuple[str, ...], second: tuple[str, ...]) -> int:
    """The textbook recursion for the longest common subsequence."""

    @cache
    def best(i: int, j: int) -> int:
        if i == len(first) or j == len(second):
            return 0
        if first[i] == second[j]:
            return 1 + best(i + 1, j + 1)
        return max(best(i + 1, j), best(i, j + 1))

    return best(0, 0)


def f_measure(overlap: int, predicted: int, expected: int) -> float:
    if predicted == 0 and expected == 0:
        return 1.0
    if overlap == 0:
        return 0.0
    precision, recall = overlap / predicted, overlap / expected
    return 2 * precision * recall / (precision + recall)


@given(first=words, second=words)
def test_token_f1_agrees_with_a_slow_obvious_implementation(first: list[str], second: list[str]):
    expected = f_measure(slow_overlap(first, second), len(first), len(second))
    assert token_f1(" ".join(first), " ".join(second)) == pytest.approx(expected, abs=1e-12)


@given(first=words, second=words)
def test_rouge_l_agrees_with_a_slow_obvious_implementation(first: list[str], second: list[str]):
    lcs = slow_lcs(tuple(first), tuple(second))
    assert lcs_length(first, second) == lcs == lcs_length(second, first)
    expected = f_measure(lcs, len(first), len(second))
    assert rouge_l(" ".join(first), " ".join(second)) == pytest.approx(expected, abs=1e-12)


@given(first=words, second=words)
def test_lcs_length_is_bounded(first: list[str], second: list[str]):
    assert lcs_length(first, first) == len(first)
    assert 0 <= lcs_length(first, second) <= min(len(first), len(second))
    assert lcs_length(first, second) <= sum((Counter(first) & Counter(second)).values())


# --- normalisation -----------------------------------------------------------


@given(text=texts)
def test_normalize_gives_single_spaced_text_without_edges(text: str):
    result = normalize(text)
    assert result == " ".join(result.split())


@given(text=texts)
def test_normalize_is_idempotent_when_no_article_is_left(text: str):
    """Normalising twice changes nothing more.

    Unless an article word survived the first pass. Articles are judged with
    the punctuation still there ("U.S.A. today" keeps its "A"), and a second
    pass no longer has that punctuation to go by. See the pinned test below.
    """
    once = normalize(text)
    assume(not ARTICLES & set(once.split()))
    assert normalize(once) == once


@given(text=texts)
def test_a_text_matches_its_own_normal_form_when_no_article_is_left(text: str):
    once = normalize(text)
    assume(once and not ARTICLES & set(once.split()))
    assert exact_match(text, once) == 1.0
    assert exact_match(once, text) == 1.0


# --- reports -----------------------------------------------------------------

# Text as a dataset or a model can produce it. A high surrogate directly
# followed by a low one is left out: JSON has no way to write that pair that
# does not read back as the single character they encode.
_PAIR_RE = re.compile("[\ud800-\udbff][\udc00-\udfff]")
report_text = st.text(st.characters(exclude_categories=()), max_size=20).filter(
    lambda text: not _PAIR_RE.search(text)
)
json_values = st.recursive(
    st.one_of(
        st.none(), st.booleans(), st.integers(-10**6, 10**6),
        st.floats(allow_nan=False, allow_infinity=False), report_text,
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=3), st.dictionaries(report_text, children, max_size=3)
    ),
    max_leaves=6,
)
METRIC_NAMES = ("exact_match", "token_f1")


@st.composite
def example_results(draw: st.DrawFn, id_: str) -> ExampleResult:
    failed = draw(st.booleans())
    counts = st.one_of(st.none(), st.integers(0, 10**6))
    return ExampleResult(
        id=id_,
        input=draw(report_text),
        expected=tuple(draw(st.lists(report_text, min_size=1, max_size=3))),
        output="" if failed else draw(report_text),
        scores={} if failed else {name: draw(st.floats(0, 1)) for name in METRIC_NAMES},
        latency_seconds=draw(st.floats(0, 1000)),
        error=draw(report_text.filter(bool)) if failed else None,
        metadata=draw(st.dictionaries(report_text, json_values, max_size=3)),
        truncated=draw(st.booleans()),
        stop_reason=draw(st.one_of(st.none(), report_text)),
        input_tokens=draw(counts),
        output_tokens=draw(counts),
    )


@st.composite
def runs(draw: st.DrawFn) -> Any:
    ids = draw(st.lists(report_text, min_size=1, max_size=5, unique=True))
    results = [draw(example_results(id_)) for id_ in ids]
    return summarise(
        results,
        METRIC_NAMES,
        model=draw(report_text),
        dataset=draw(report_text),
        started_at="2026-01-01T00:00:00+00:00",
        duration_seconds=draw(st.floats(0, 1000)),
        concurrency=draw(st.integers(1, 64)),
        seed=draw(st.integers(0, 5)),
        group_by=draw(st.one_of(st.none(), report_text)),
    )


@settings(max_examples=60)
@given(run=runs())
def test_a_report_survives_being_written_and_read_back(run: Any):
    with tempfile.TemporaryDirectory() as folder:
        json_path, markdown_path = write_reports(run, Path(folder))
        on_disk = json.loads(json_path.read_text(encoding="utf-8"))
        data, results = load_run(json_path)
        loaded = load_report(json_path)
        markdown = markdown_path.read_text(encoding="utf-8")

    # Everything the run holds is in the file, and reads back the same.
    assert on_disk == json.loads(json.dumps(run.to_dict()))
    assert [result.to_dict() for result in results] == [r.to_dict() for r in run.results]
    assert data["aggregate"] == {k: round(v, 4) for k, v in run.aggregate.items()}
    # The Markdown report has one table row per example and nothing spills over a line.
    assert markdown == render_markdown(run).encode("utf-8", "backslashreplace").decode("utf-8")
    assert sum(1 for line in markdown.splitlines() if line.startswith("| ")) >= len(run.results)
    # A report compared with itself has no changes.
    comparison = compare_reports(loaded, loaded)
    assert comparison.compared == len(run.results)
    assert not (comparison.improved or comparison.regressed or comparison.mixed)
    assert not (comparison.added or comparison.removed or comparison.redefined)
    assert all(pair.delta == 0 for pair in comparison.aggregate.values())


@settings(max_examples=60)
@given(data=st.data())
def test_partial_results_survive_being_written_and_read_back(data: st.DataObject):
    ids = data.draw(st.lists(report_text, min_size=1, max_size=5, unique=True))
    results = [data.draw(example_results(id_)) for id_ in ids]
    settings_ = run_settings("m", None, None)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "results.jsonl"
        with PartialWriter(path, settings_) as writer:
            for result in results:
                writer.write(result)
        loaded = load_partial(path, settings_)
    kept = [result for result in results if result.error is None]
    assert [loaded[result.id].to_dict() for result in kept] == [r.to_dict() for r in kept]
    assert set(loaded) == {result.id for result in kept}


@given(text=texts, limit=st.one_of(st.none(), st.integers(4, 100)))
def test_a_table_cell_is_one_line_with_every_pipe_escaped(text: str, limit: int | None):
    cell = table_cell(text, limit)
    assert cell
    assert "\n" not in cell and "\r" not in cell
    # Every pipe has an odd number of backslashes in front of it.
    for match in re.finditer(r"(\\*)\|", cell):
        assert len(match[1]) % 2 == 1


# --- datasets and thresholds ---------------------------------------------------


@given(record=json_values, line=st.integers(1, 10**6))
def test_parse_example_raises_nothing_but_dataset_error(record: Any, line: int):
    try:
        example = parse_example(record, line, f"d.jsonl:{line}")
    except DatasetError:
        return
    assert isinstance(example.id, str)
    assert example.expected and all(isinstance(item, str) for item in example.expected)


@settings(max_examples=60)
@given(content=st.one_of(st.binary(max_size=200), st.text(max_size=200).map(str.encode)))
def test_load_jsonl_raises_nothing_but_dataset_error(content: bytes):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "d.jsonl"
        path.write_bytes(content)
        try:
            examples = load_jsonl(path)
        except DatasetError:
            return
    assert examples


@settings(max_examples=60)
@given(
    rows=st.lists(
        st.tuples(report_text, st.lists(report_text, min_size=1, max_size=3)), min_size=1, max_size=5
    ),
    newline=st.sampled_from(["\n", "\r\n"]),
)
def test_a_dataset_survives_being_written_and_read_back(
    rows: list[tuple[str, list[str]]], newline: str
):
    examples = [
        Example(id=f"q{number}", input=input_, expected=tuple(expected), line_number=number + 1)
        for number, (input_, expected) in enumerate(rows)
    ]
    lines = [
        json.dumps({"id": e.id, "input": e.input, "expected": list(e.expected)}) for e in examples
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "d.jsonl"
        path.write_bytes((newline.join(lines) + newline).encode("ascii"))
        assert load_jsonl(path) == examples


@given(specs=st.lists(st.text(max_size=25), max_size=3))
def test_parse_thresholds_raises_nothing_but_threshold_error(specs: list[str]):
    try:
        thresholds = parse_thresholds(specs, ["exact_match", "token_f1"])
    except ThresholdError:
        return
    assert all(0 <= value <= 1 for value in thresholds.values())


# --- confidence intervals ------------------------------------------------------

score_lists = st.lists(st.floats(0, 1), min_size=2, max_size=20)


@settings(max_examples=60)
@given(scores=score_lists, seed=st.integers(0, 100))
def test_an_interval_holds_the_mean_and_stays_inside_the_scores(scores: list[float], seed: int):
    interval = bootstrap_means({"m": scores}, seed=seed).intervals["m"]
    assert interval is not None
    mean = math.fsum(scores) / len(scores)
    assert min(scores) - 1e-12 <= interval.low <= interval.high <= max(scores) + 1e-12
    assert interval.low - 1e-12 <= mean <= interval.high + 1e-12


@settings(max_examples=40)
@given(scores=score_lists, seed=st.integers(0, 100))
def test_an_interval_narrows_as_the_sample_grows(scores: list[float], seed: int):
    """Sixteen times the same scores is the same picture with sixteen times the
    evidence, so the interval must not be wider (in theory it is a quarter)."""
    small = bootstrap_means({"m": scores}, seed=seed, resamples=400).intervals["m"]
    large = bootstrap_means({"m": scores * 16}, seed=seed, resamples=400).intervals["m"]
    assert small is not None and large is not None
    assert large.high - large.low <= small.high - small.low + 1e-12


@given(scores=score_lists, seed=st.integers(0, 100))
def test_the_same_scores_and_seed_give_the_same_interval(scores: list[float], seed: int):
    first = bootstrap_means({"m": scores, "other": scores[::-1]}, seed=seed, resamples=50)
    second = bootstrap_means({"m": scores}, seed=seed, resamples=50)
    assert first.intervals["m"] == second.intervals["m"]


@given(value=st.floats(0, 1), size=st.integers(2, 30))
def test_equal_scores_give_an_interval_of_zero_width(value: float, size: int):
    interval = bootstrap_means({"m": [value] * size}, resamples=50).intervals["m"]
    assert interval is not None
    assert interval.low == pytest.approx(value) == interval.high


# --- inputs that broke a property once ---------------------------------------


def run_of_one(**overrides: Any) -> Any:
    result = ExampleResult(
        id="q", input="in", expected=("out",), output="out",
        scores={"exact_match": 1.0, "token_f1": 1.0}, latency_seconds=0.0,
    )
    settings_: dict[str, Any] = {
        "model": "m", "dataset": "d", "started_at": "", "duration_seconds": 0.0, "concurrency": 1,
    }
    return summarise([result], METRIC_NAMES, **{**settings_, **overrides})


@pytest.mark.parametrize("name", ["\r", "a\nb", "a\r\nb", "a\u2028b", "a\x0cb"])
def test_a_line_break_in_a_name_does_not_break_the_markdown_report(name: str):
    """Found by hypothesis with ``dataset='\\r'``: the name was copied into the
    details list as it was, so the list item ended in the middle."""
    markdown = render_markdown(run_of_one(model=name, dataset=name, group_by=name))
    assert markdown.splitlines() == markdown.split("\n")[:-1]  # "\n" is the only line break
    lines = markdown.split("\n")
    assert sum(1 for line in lines if line.startswith("- Model: `")) == 1
    assert sum(1 for line in lines if line.startswith("- Dataset: `")) == 1
    assert sum(1 for line in lines if line.startswith("## Scores by `")) == 1
    assert all(line.count("`") % 2 == 0 for line in lines if line.startswith(("- ", "## ")))


def test_conflicting_inline_flags_are_a_metric_error():
    """Found while writing the property above: ``re`` reports this one with a
    plain ValueError, which went past the pattern check as a traceback."""
    with pytest.raises(MetricError, match="invalid regular expression"):
        compile_pattern("(?a)(?u)a")
    with pytest.raises(MetricError):
        regex_match("a", "(?a)(?u)a")


def test_normalising_twice_can_remove_a_letter_that_was_kept_as_a_label():
    """The documented exception to idempotence. The "A" of "U.S.A." is kept
    because of the points around it; the result has no points any more."""
    once = normalize("U.S.A. today")
    assert once == "u s a today"
    assert normalize(once) == "u s today"
    # Scoring never normalises twice, so the label still counts:
    assert exact_match("U.S. today", "U.S.A. today") == 0.0


def test_a_reference_of_punctuation_only_decides_the_tokens():
    """The documented exception to symmetry: with "%" as the reference,
    punctuation is kept on both sides; with "a%" as the reference it is not."""
    assert token_f1("%", "a%") == 0.0
    assert token_f1("a%", "%") == pytest.approx(2 / 3)
