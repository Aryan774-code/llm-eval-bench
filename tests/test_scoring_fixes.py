"""Tests for the 0.2.0 scoring fixes and the regular expression guard."""

from __future__ import annotations

import time

import pytest

from evalbench.metrics import (
    MAX_PATTERN_LENGTH,
    MetricError,
    compile_pattern,
    contains,
    exact_match,
    normalize,
    regex_match,
    token_f1,
    validate_reference,
)

# --- articles ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("U.S.", "U.S.A."),
        ("Vitamin", "Vitamin A"),
        ("Plan", "Plan A"),
        ("A B", "B"),
        ("Plan A is best", "Plan is best"),
        ("U.S.A. team", "U.S. team"),
    ],
)
def test_a_letter_that_is_not_an_article_is_kept(prediction: str, reference: str):
    assert exact_match(prediction, reference) == 0.0
    assert exact_match(reference, prediction) == 0.0
    assert token_f1(prediction, reference) < 1.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("The Paris", "Paris"),
        ("a cat", "cat"),
        ("An apple", "apple"),
        ("It is a dog.", "it is dog"),
        ("Yes. A dog", "yes dog"),
        ('"The cat"', "cat"),
        ("the 5", "5"),
    ],
)
def test_real_articles_are_still_ignored(prediction: str, reference: str):
    assert exact_match(prediction, reference) == 1.0


def test_contains_does_not_find_a_label_that_is_missing():
    assert contains("Take Vitamin daily", "Vitamin A") == 0.0
    assert contains("Take Vitamin A daily", "Vitamin A") == 1.0


# --- minus signs ------------------------------------------------------------


@pytest.mark.parametrize("dash", ["\u2013", "\u2014", "\u2212", "\u2012", "\uff0d"])
def test_any_dash_before_a_number_is_a_minus_sign(dash: str):
    assert exact_match(f"{dash}5", "5") == 0.0
    assert exact_match("5", f"{dash}5") == 0.0
    assert exact_match(f"{dash}5", "-5") == 1.0


def test_a_dash_inside_a_range_is_not_a_minus_sign():
    assert exact_match("pages 3\u20135", "pages 3-5") == 1.0
    assert normalize("covid\u201319") == normalize("covid-19") == "covid 19"


# --- exponents --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raised", "typed", "glued"),
    [
        ("10\u00b2", "10^2", "102"),
        ("10\u2079", "10^9", "109"),
        ("10\u00b2\u00b3", "10^23", "1023"),
        ("1.5 x 10\u207b\u00b3", "1.5 x 10^-3", "1.5 x 10-3"),
        ("3.5\u00b2", "3.5^2", "3.52"),
        ("1,000\u00b2", "1000^2", "10002"),
        ("\uff11\uff10\u00b2", "10^2", "102"),
        ("10\u200b\u00b2", "10^2", "102"),  # an invisible character between the two
        ("2\u00b3 = 8", "2^3 = 8", "23 = 8"),
        ("x\u00b2 + y\u00b2", "x^2 + y^2", "x2 + y2"),
        ("E = mc\u00b2", "E = mc^2", "E = mc2"),
        ("2\u207f", "2^n", "2n"),
        ("(a+b)\u00b2", "(a+b)^2", "(a+b)2"),
        ("x\u2081\u00b2", "x1^2", "x12"),
        ("50\u00b9 people", "50^1 people", "501 people"),  # a footnote mark
    ],
)
def test_a_raised_number_is_an_exponent_and_not_a_digit_of_the_number(
    raised: str, typed: str, glued: str
):
    assert exact_match(raised, typed) == 1.0
    assert exact_match(raised, glued) == exact_match(glued, raised) == 0.0
    assert contains(f"The result is {raised}.", typed) == 1.0
    assert contains(f"The result is {raised}.", glued) == 0.0


@pytest.mark.parametrize("unit", ["m", "km", "cm", "mm", "\u00b5m", "in", "ft", "yd", "mi", "M"])
def test_square_and_cubic_units_are_equal_however_they_are_typed(unit: str):
    for raised, digit in (("\u00b2", "2"), ("\u00b3", "3")):
        for number in ("50 ", "50"):
            written = [f"{number}{unit}{power}" for power in (raised, digit, f"^{digit}")]
            assert exact_match(written[0], written[1]) == 1.0
            assert exact_match(written[0], written[2]) == 1.0
    assert exact_match("9.8 m/s\u00b2", "9.8 m/s^2") == exact_match("9.8 m/s\u00b2", "9.8 m/s2") == 1.0


@pytest.mark.parametrize(
    ("raised", "typed"),
    [
        ("CO\u2082", "CO2"), ("H\u2082O", "H2O"),  # lowered digits
        ("\u00bd", "1/2"), ("1\u00bd", "1 1/2"), ("\u00b9\u2044\u2082", "1/2"),  # fractions
        ("Ca\u00b2\u207a", "Ca2+"), ("Na\u207a", "Na+"),  # charges
        ("1\u02e2\u1d57", "1st"), ("2\u207f\u1d48", "2nd"), ("1\u00ba", "1o"),  # ordinals
        ("\u00b2\u00b3\u2075U", "235U"), ("\u00b9 See below", "1 See below"),  # nothing in front
        ("50 m\u00b2", "50 m2"), ("20 km\u00b3", "20 km3"),
    ],
)
def test_other_raised_and_lowered_characters_read_as_before(raised: str, typed: str):
    assert exact_match(raised, typed) == exact_match(typed, raised) == 1.0


def test_a_fraction_of_raised_and_lowered_digits_is_set_apart_from_its_number():
    assert exact_match("1\u00b9\u2044\u2082", "1 1/2") == exact_match("1\u00b9\u2044\u2082", "1\u00bd") == 1.0


# --- numbers and Unicode ----------------------------------------------------


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("1,000", "1000"),
        ("12,345,678", "12345678"),
        ("\uff14\uff12", "42"),
        ("Paris\u200b", "Paris"),
        ("\ufeffParis", "Paris"),
        ("STRASSE", "stra\u00dfe"),
        ("\ufb01sh", "fish"),
    ],
)
def test_numeric_and_unicode_forms_match(prediction: str, reference: str):
    assert exact_match(prediction, reference) == 1.0
    assert exact_match(reference, prediction) == 1.0
    assert token_f1(prediction, reference) == 1.0
    assert contains(f"it is {prediction} ok", reference) == 1.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [("1,2", "12"), ("1,0000", "10000"), ("0.123,456", "0.123456"), ("1,000", "1001")],
)
def test_commas_that_do_not_group_digits_are_not_removed(prediction: str, reference: str):
    assert exact_match(prediction, reference) == 0.0


# --- regular expressions ----------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    [r"(a+)+$", r"(a*)*", r"(\w+\s?)*", r"(a+|b)+", r"((a+))+", r"(?:a+)+", r"(.*)+", r"(a+)*?b",
     r"(a{1,20}){1,20}"],
)
def test_nested_repeats_are_refused_quickly(pattern: str):
    started = time.perf_counter()
    with pytest.raises(MetricError, match="unsafe regular expression"):
        regex_match("a" * 40 + "!", pattern)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    "pattern",
    [r"^\d+$", r"(\d+,)*\d+", r"(ab+c)+", r"(\d{1,3},)+", r"colou?r", r"(a|b)+", r"\b(?:yes|no)\b.*",
     r"^(\w+)\s(\w+)$"],
)
def test_ordinary_patterns_pass_the_guard(pattern: str):
    compile_pattern(pattern)


def test_an_overlong_pattern_is_refused():
    with pytest.raises(MetricError, match="characters long"):
        regex_match("x", "a" * (MAX_PATTERN_LENGTH + 1))
    assert regex_match("a" * MAX_PATTERN_LENGTH, "a" * MAX_PATTERN_LENGTH) == 1.0


def test_validate_reference_only_checks_regex_match():
    validate_reference("exact_match", "(unclosed")
    with pytest.raises(MetricError, match="invalid regular expression"):
        validate_reference("regex_match", "(unclosed")
