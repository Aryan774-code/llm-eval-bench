"""The hand-checked reference cases, and the numbers the README quotes from them."""

from __future__ import annotations

import importlib.util
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from evalbench.metrics import contains, exact_match, normalize, rouge_l, token_f1

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reference_cases import (
    FIXED_IN_0_3_0,
    FIXED_IN_0_6_0,
    FIXED_IN_0_6_1,
    FIXED_IN_0_6_2,
    KNOWN_DISAGREEMENTS,
    NORMALISATION_PAIRS,
    ROUGE_L_CASES,
    TOKEN_F1_CASES,
)

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location(
        "measure_quality", ROOT / "scripts" / "measure_quality.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sets_are_as_large_as_promised():
    assert len(TOKEN_F1_CASES) >= 20
    assert len(ROUGE_L_CASES) >= 20
    assert len(NORMALISATION_PAIRS) >= 40
    assert len(set(TOKEN_F1_CASES)) == len(TOKEN_F1_CASES)
    assert len(set(ROUGE_L_CASES)) == len(ROUGE_L_CASES)
    assert len({pair[:2] for pair in NORMALISATION_PAIRS}) == len(NORMALISATION_PAIRS)


@pytest.mark.parametrize(("prediction", "reference", "expected"), TOKEN_F1_CASES)
def test_token_f1_gives_the_hand_worked_value(prediction: str, reference: str, expected: Fraction):
    assert token_f1(prediction, reference) == pytest.approx(float(expected), abs=1e-12)


@pytest.mark.parametrize(("prediction", "reference", "expected"), ROUGE_L_CASES)
def test_rouge_l_gives_the_hand_worked_value(prediction: str, reference: str, expected: Fraction):
    assert rouge_l(prediction, reference) == pytest.approx(float(expected), abs=1e-12)


@pytest.mark.parametrize(("prediction", "reference", "should_match"), NORMALISATION_PAIRS)
def test_exact_match_on_the_normalisation_pairs(
    prediction: str, reference: str, should_match: bool
):
    matched = exact_match(prediction, reference) == 1.0
    if (prediction, reference) in KNOWN_DISAGREEMENTS:
        # A documented limit. If this starts to agree, move the pair out of the list.
        assert matched != should_match
    else:
        assert matched == should_match


def test_known_disagreements_are_pairs_of_the_table():
    pairs = {pair[:2] for pair in NORMALISATION_PAIRS}
    assert set(KNOWN_DISAGREEMENTS) <= pairs
    fixed = {*FIXED_IN_0_3_0, *FIXED_IN_0_6_0, *FIXED_IN_0_6_1, *FIXED_IN_0_6_2}
    assert fixed <= pairs
    assert not fixed & set(KNOWN_DISAGREEMENTS)


def test_the_script_reports_the_same_and_exits_cleanly(capsys: pytest.CaptureFixture[str]):
    script = load_script()
    assert script.main() == 0
    out = capsys.readouterr().out
    total = len(NORMALISATION_PAIRS)
    assert f"token_f1: {len(TOKEN_F1_CASES)} of {len(TOKEN_F1_CASES)} hand-worked" in out
    assert f"rouge_l: {len(ROUGE_L_CASES)} of {len(ROUGE_L_CASES)} hand-worked" in out
    assert f"{total - len(KNOWN_DISAGREEMENTS)} of {total} pairs agree" in out


def test_the_readme_quotes_the_measured_numbers():
    """The README states the agreement with its sample sizes; keep it true."""
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    numbers = load_script().summary()
    for name in ("token_f1", "rouge_l"):
        agreeing, total = numbers[name]
        assert re.search(rf"`{name}` \| {total} \| {agreeing} \|", readme), name
    agreeing, total = numbers["normalisation"]
    in_0_6_1 = agreeing - len(FIXED_IN_0_6_2)
    in_0_6_0 = in_0_6_1 - len(FIXED_IN_0_6_1)
    in_0_3_0 = in_0_6_0 - len(FIXED_IN_0_6_0)
    in_0_2_0 = in_0_3_0 - len(FIXED_IN_0_3_0)
    measured = (total, in_0_2_0, in_0_3_0, in_0_6_0, in_0_6_1, agreeing)
    assert f"| {' | '.join(str(number) for number in measured)} |" in readme
    should = sum(1 for _, _, should_match in NORMALISATION_PAIRS if should_match)
    assert f"{should} of the pairs should match and {total - should} should not" in readme
    assert "synthetic" in readme


# --- the three bugs the table exposed, fixed in 0.3.0 -------------------------


def test_a_decimal_point_is_kept():
    assert normalize("3.14") == "3.14"
    assert normalize("Pi is 3.14.") == "pi is 3.14"
    assert exact_match("3.14", "3 14") == 0.0
    assert exact_match("3.14", "3.14") == 1.0
    assert exact_match("The value is 3.14.", "value is 3.14") == 1.0
    # A wrong decimal no longer earns half marks for its whole part.
    assert token_f1("3.14", "3.15") == 0.0
    # ... and neither half of a decimal is found in it.
    assert contains("3.14", "3") == 0.0
    assert contains("3.14", "14") == 0.0
    assert contains("about 3.14 metres", "3.14") == 1.0


def test_a_leading_decimal_point_gets_its_zero():
    assert exact_match(".5", "5") == 0.0
    assert exact_match(".5", "0.5") == 1.0
    assert exact_match("-.5", "-0.5") == 1.0
    assert normalize("a.5") == "a 5"  # not a number: the point is punctuation


def test_a_point_that_is_not_a_decimal_point_is_still_punctuation():
    assert normalize("3. Paris") == "3 paris"
    assert normalize("It was 3.") == "it was 3"
    # Two points make a date or a version, not a decimal number.
    assert normalize("12.05.2024") == "12 05 2024"
    assert exact_match("12.05.2024", "12/05/2024") == 1.0
    assert normalize("1,000.50") == "1000.50"


def test_a_fraction_character_equals_the_typed_fraction():
    assert exact_match("\u00bd", "1/2") == 1.0
    assert exact_match("\u00be cup", "3/4 cup") == 1.0
    assert exact_match("\u00bd", "12") == 0.0
