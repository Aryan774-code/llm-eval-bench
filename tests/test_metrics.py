import time

import pytest

from evalbench.metrics import (
    METRICS,
    MetricError,
    contains,
    exact_match,
    lcs_length,
    normalize,
    regex_match,
    resolve_metrics,
    rouge_l,
    score,
    token_f1,
)


def test_normalize_lowercases_and_strips_punctuation_and_articles():
    assert normalize("  The Quick,  brown fox! ") == "quick brown fox"
    assert normalize("An apple a day") == "apple day"


def test_normalize_keeps_words_that_only_contain_an_article():
    assert normalize("theme another") == "theme another"


# --- exact_match ------------------------------------------------------------


def test_exact_match_ignores_case_punctuation_and_articles():
    assert exact_match("The Eiffel Tower.", "eiffel tower") == 1.0


def test_exact_match_fails_on_extra_words():
    assert exact_match("It is Paris", "Paris") == 0.0


def test_exact_match_of_two_empty_strings():
    assert exact_match("", "") == 1.0


# --- contains ---------------------------------------------------------------


def test_contains_finds_reference_inside_a_longer_answer():
    assert contains("The capital of Japan is Tokyo.", "Tokyo") == 1.0
    assert contains("Water boils at 100 degrees Celsius.", "100 degrees celsius") == 1.0


def test_contains_matches_whole_tokens_only():
    assert contains("concatenate", "cat") == 0.0


def test_contains_requires_adjacent_tokens_in_order():
    assert contains("new shiny york", "new york") == 0.0


def test_contains_with_empty_reference_or_prediction():
    assert contains("anything", "") == 0.0
    assert contains("", "something") == 0.0


# --- regex_match ------------------------------------------------------------


def test_regex_match_searches_case_insensitively():
    assert regex_match("The answer is 42.", r"\b42\b") == 1.0
    assert regex_match("PARIS", "paris") == 1.0
    assert regex_match("The answer is 420.", r"\b42\b") == 0.0


def test_regex_match_supports_anchors_for_full_match():
    assert regex_match("yes", r"^(yes|no)$") == 1.0
    assert regex_match("yes, probably", r"^(yes|no)$") == 0.0


def test_regex_match_rejects_invalid_patterns():
    with pytest.raises(MetricError, match="invalid regular expression"):
        regex_match("text", "(unclosed")


# --- token_f1 ---------------------------------------------------------------


def test_token_f1_identical_and_disjoint():
    assert token_f1("jane austen", "Jane Austen") == 1.0
    assert token_f1("venus", "mars") == 0.0


def test_token_f1_partial_overlap():
    # prediction tokens: capital of japan is tokyo (5), reference: tokyo (1), overlap 1
    # precision 1/5, recall 1/1 -> F1 = 2 * 0.2 * 1 / 1.2
    assert token_f1("The capital of Japan is Tokyo.", "Tokyo") == pytest.approx(1 / 3)


def test_token_f1_ignores_order():
    assert token_f1("two one three", "three two one") == 1.0


def test_token_f1_counts_repeats_as_a_multiset():
    # prediction: x x x (3), reference: x y (2), overlap 1 -> P 1/3, R 1/2 -> F1 0.4
    assert token_f1("x x x", "x y") == pytest.approx(0.4)


def test_token_f1_empty_cases():
    assert token_f1("", "") == 1.0
    assert token_f1("", "something") == 0.0
    assert token_f1("something", "") == 0.0


# --- rouge_l ----------------------------------------------------------------


def test_lcs_length_basic_cases():
    assert lcs_length(list("ABCBDAB"), list("BDCABA")) == 4
    assert lcs_length([], ["a"]) == 0
    assert lcs_length(["a", "b"], ["a", "b"]) == 2
    assert lcs_length(["a", "b", "c"], ["c", "b", "a"]) == 1


def test_lcs_length_is_symmetric():
    first, second = ["one", "two", "three", "four"], ["two", "four", "five"]
    assert lcs_length(first, second) == lcs_length(second, first) == 2


def test_rouge_l_identical_and_disjoint():
    assert rouge_l("police killed gunman", "Police killed the gunman.") == 1.0
    assert rouge_l("alpha beta", "gamma delta") == 0.0


def test_rouge_l_hand_computed_value():
    # prediction: police kill gunman (3), reference: police killed gunman (3)
    # LCS = police, gunman = 2 -> P 2/3, R 2/3 -> F1 2/3
    assert rouge_l("police kill the gunman", "the police killed the gunman") == pytest.approx(2 / 3)


def test_rouge_l_is_order_sensitive_where_token_f1_is_not():
    prediction, reference = "three two one", "one two three"
    assert token_f1(prediction, reference) == 1.0
    assert rouge_l(prediction, reference) == pytest.approx(1 / 3)


def test_rouge_l_empty_cases():
    assert rouge_l("", "") == 1.0
    assert rouge_l("", "something") == 0.0


# --- registry and multi-reference scoring -----------------------------------


@pytest.mark.parametrize("name", sorted(set(METRICS) - {"llm_judge"}))
def test_every_metric_stays_within_zero_and_one(name: str):
    for prediction, reference in [("a b c", "a b"), ("", "a"), ("same", "same"), ("x", "y")]:
        assert 0.0 <= METRICS[name](prediction, reference) <= 1.0


def test_resolve_metrics_preserves_order_and_drops_repeats():
    resolved = resolve_metrics(["rouge_l", "exact_match", "rouge_l"])
    assert list(resolved) == ["rouge_l", "exact_match"]
    assert resolved["exact_match"] is exact_match


def test_resolve_metrics_rejects_unknown_and_empty():
    with pytest.raises(MetricError, match="unknown metric 'bleu'"):
        resolve_metrics(["bleu"])
    with pytest.raises(MetricError, match="at least one metric"):
        resolve_metrics([])


def test_score_takes_the_best_reference():
    assert score(exact_match, "100", ["one hundred", "100"]) == 1.0
    assert score(token_f1, "100 degrees", ["100", "100 degrees celsius"]) == pytest.approx(0.8)


# --- references that normalisation would erase, signs and accents ------------


@pytest.mark.parametrize("metric", [exact_match, token_f1, rouge_l, contains])
@pytest.mark.parametrize(
    ("prediction", "reference"),
    [("", "A"), ("The", "A"), ("B", "A"), ("", "?"), ("*", "%"), ("-5", "5"), ("5", "-5")],
)
def test_wrong_answers_do_not_match_a_short_reference(metric, prediction: str, reference: str):
    assert metric(prediction, reference) == 0.0


@pytest.mark.parametrize("metric", [exact_match, token_f1, rouge_l, contains])
@pytest.mark.parametrize(
    ("prediction", "reference"),
    [("a.", "A"), ("%", "%"), ("-5", "-5"), ("\u22125", "-5"), ("cafe\u0301", "caf\u00e9")],
)
def test_right_answers_match_a_short_reference(metric, prediction: str, reference: str):
    assert metric(prediction, reference) == 1.0


def test_contains_finds_an_article_or_symbol_reference():
    assert contains("The answer is A.", "A") == 1.0
    assert contains("Use the % operator.", "%") == 1.0


def test_normalize_does_not_strip_an_accented_letter_as_an_article():
    assert normalize("a\u0300 la carte") == normalize("\u00e0 la carte") == "\u00e0 la carte"


def test_hyphens_that_are_not_a_sign_are_still_removed():
    assert normalize("COVID-19, 2024-12-25 (3)-5") == "covid 19 2024 12 25 3 5"


def test_an_empty_reference_only_matches_an_empty_prediction():
    for metric in (exact_match, token_f1, rouge_l):
        assert metric(" ", "") == 1.0
        assert metric("the", "") == metric("!!!", "") == 0.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("**The Eiffel Tower**", "Eiffel Tower"),
        ("*The Eiffel Tower*", "Eiffel Tower"),
        ("__The Eiffel Tower__", "Eiffel Tower"),
        ("The **Eiffel Tower**", "Eiffel Tower"),
        ("**The** Eiffel Tower", "Eiffel Tower"),
        ('**"The Eiffel Tower"**', "Eiffel Tower"),
        ("It is **the Eiffel Tower**.", "it is Eiffel Tower"),
        ("**Yes.** A dog", "yes dog"),
        ("**An** apple", "an apple"),
        ("state-of-the-art", "state of the art"),
        ("state\u2011of\u2011the\u2011art", "state of the art"),
        ("out-of-the-box", "Out of the box"),
        ("cat-and-a-half", "cat and a half"),
    ],
)
def test_emphasis_and_hyphens_do_not_hide_an_article(prediction: str, reference: str) -> None:
    for metric in (exact_match, contains, token_f1, rouge_l):
        assert metric(prediction, reference) == 1.0, metric.__name__


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("**A** is correct", "A"),  # a label in bold, not an article
        ("Plan **A** is best", "A"),
        ("The answer is **A**", "A"),
        ("Vitamin-A-rich food", "A"),
    ],
)
def test_an_emphasised_label_is_not_an_article(prediction: str, reference: str) -> None:
    assert contains(prediction, reference) == 1.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("**The Louvre**", "Eiffel Tower"),
        ("A-level", "level"),
        ("3-a-2", "3 2"),
        ("x-a-y", "x y"),
        ("2*a cats", "2 cats"),
    ],
)
def test_emphasis_and_hyphens_do_not_make_wrong_answers_equal(
    prediction: str, reference: str
) -> None:
    assert exact_match(prediction, reference) == 0.0


def test_long_runs_of_emphasis_are_fast() -> None:
    started = time.perf_counter()
    normalize("*" * 200_000 + " " + "_a" * 50_000 + "-a" * 50_000)
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("line_break", ["\n", "\r\n", " \n\n", "\u2028"])
@pytest.mark.parametrize("before", ["", "Answer: ", "Option:", "**Choice:** ", "I am sure.\n"])
def test_a_capital_a_at_the_end_of_a_line_is_a_label(before: str, line_break: str) -> None:
    output = f"{before}A{line_break}Paris is the capital of France."
    assert contains(output, "A") == 1.0
    assert contains(output, "B") == 0.0
    assert exact_match(output, f"{before}{line_break}Paris is the capital of France.") == 0.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("A dog barks", "dog barks"),
        ("Note: A dog barks", "note dog barks"),
        ("It is late.\nA dog barks", "It is late. Dog barks"),
        ("The\nEiffel Tower", "Eiffel Tower"),
        ("It is a\ndog", "it is dog"),
    ],
)
def test_an_article_is_still_removed_around_a_line_break(prediction: str, reference: str) -> None:
    assert exact_match(prediction, reference) == 1.0


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
@pytest.mark.parametrize(
    ("text", "ending"),
    [
        ("I'd pick B", "D"),
        ("I don't know", "T"),
        ("I'M SURE", "M"),
        ("They're here", "re"),
        ("I've seen it", "ve"),
        ("we'll see", "ll"),
        ("You shouldn't've", "ve"),
    ],
)
def test_a_contraction_is_one_word(text: str, ending: str, apostrophe: str) -> None:
    typed = text.replace("'", apostrophe)
    assert contains(typed, ending) == 0.0
    assert exact_match(typed, text) == 1.0
    assert contains(f"Well, {typed}.", text) == 1.0


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_other_apostrophes_still_split(apostrophe: str) -> None:
    assert contains(f"Paris{apostrophe}s mayor", "Paris") == 1.0
    assert contains(f"the players{apostrophe} bus", "players") == 1.0
    assert contains(f"It is {apostrophe}D{apostrophe}", "D") == 1.0
    assert exact_match(f"Pat O{apostrophe}Reilly", "Pat O Reilly") == 1.0


@pytest.mark.parametrize(
    ("prediction", "reference"),
    [
        ("12,500, of whom 300 left", "12500"),
        ("It rose to 1,000,000, then fell", "1,000,000"),
        ("1,000, 2,000 and 3,000", "1000 2000 and 3000"),
    ],
)
def test_a_comma_after_a_grouped_number_ends_it(prediction: str, reference: str) -> None:
    assert contains(prediction, reference) == 1.0


@pytest.mark.parametrize("text", ["about 1,000, or so", "about 12,500, or so"])
def test_a_part_of_a_grouped_number_is_not_found_in_it(text: str) -> None:
    for part in ("1", "12", "000", "500"):
        assert contains(text, part) == 0.0


def test_commas_between_other_digits_are_kept() -> None:
    assert normalize("1,000,2") == "1 000 2"
    assert normalize("1,0000") == "1 0000"


@pytest.mark.parametrize("currency", ["$", "\u20ac", "\u00a3", "\u00a5", "\u20b9"])
@pytest.mark.parametrize("dash", ["-", "\u2013", "\u2212"])
def test_the_sign_of_an_amount_is_kept(currency: str, dash: str) -> None:
    for amount in ("5", "5.50", ".5", "1,000"):
        negative = f"{dash}{currency}{amount}"
        assert exact_match(negative, f"{currency}{amount}") == 0.0
        assert contains(f"a change of {negative} a day", f"{currency}{amount}") == 0.0
        assert exact_match(negative, f"-{currency}{amount}") == 1.0
        assert exact_match(f"{currency}{dash}{amount}", negative) == 1.0


@pytest.mark.parametrize("dash", ["-", "\u2013", "\u2212"])
@pytest.mark.parametrize(
    ("positive", "after_currency"),
    [
        ("US${}", "US${}{}"), ("R${}", "R${}{}"), ("hk${}", "hk${}{}"),  # letters and a sign
        ("\u20ac {}", "\u20ac {}{}"), ("$ {}", "$ {}{}"), ("US$\u00a0{}", "US$ {}{}"),
        ("USD {}", "USD {}{}"), ("eur {}", "EUR {}{}"),  # currency codes
    ],
)
def test_the_sign_of_an_amount_with_letters_or_a_space_is_kept(
    dash: str, positive: str, after_currency: str
) -> None:
    for number in ("5", "5.50", ".5", "1,000"):
        amount = positive.format(number)
        assert exact_match(f"{dash}{amount}", amount) == 0.0
        assert contains(f"a change of {dash}{amount} a day", amount) == 0.0
        assert exact_match(f"{dash}{amount}", f"-{amount}") == 1.0
        assert exact_match(after_currency.format(dash, number), f"-{amount}") == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "sub-US$5", "US$3-US$5", "US$3\u2013US$5", "USD 3-USD 5", "- US$5", "- USD 5",
        "- \u20ac 5", "(loss)-US$5", "sub-USD 5", "-try 5", "EUR/USD-USD 5", "a -b 5",
    ],
)
def test_a_dash_near_letters_or_a_space_can_still_be_punctuation(text: str) -> None:
    assert contains(text, text.split("-")[-1].split("\u2013")[-1]) == 1.0
    assert normalize(text) == normalize(text.replace("-", " ").replace("\u2013", " "))


@pytest.mark.parametrize(
    "text", ["$3-$5", "$3\u2013$5", "3\u20ac-\u20ac5", "- $5", "US-$5", "(loss)-$5"]
)
def test_a_dash_that_is_not_a_sign_stays_punctuation(text: str) -> None:
    amount = text[-2:]
    assert contains(text, amount) == 1.0
    assert normalize(text) == normalize(text.replace("-", " ").replace("\u2013", " "))


@pytest.mark.parametrize(
    "text",
    [
        "A" + " " * 131_072 + "\nx",
        "A" + "\n" * 131_072,
        "A \n" * 43_691,
        ": A\n" * 32_768,
        "I'd " * 32_768,
        "n't" * 43_691,
        "'" * 131_072,
        "1,000, " * 18_725,
        "1" + ",000" * 32_768 + ",0",
        "-$" * 65_536,
        "$-5" * 43_691,
    ],
    ids=lambda text: repr(text[:8]),
)
def test_normalising_a_long_text_is_fast(text: str) -> None:
    started = time.perf_counter()
    normalize(text)
    assert time.perf_counter() - started < 5
