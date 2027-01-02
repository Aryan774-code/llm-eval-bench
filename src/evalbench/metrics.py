"""Scoring metrics, implemented without third-party libraries.

Every metric is a function ``(prediction, reference) -> float`` returning a
value in ``[0.0, 1.0]``. When an example lists several references,
:func:`score` takes the best one.

Text metrics compare *normalised* text:

* compatibility forms are unified (NFKC), so fullwidth "４２" equals "42";
* case is folded with ``str.casefold``, so "STRASSE" equals "straße";
* zero-width and other invisible format characters are removed;
* the commas of a grouped number are removed, so "1,000" equals "1000";
* a fraction typed as one character equals the typed-out one: "½" and "1/2";
* a raised number is an exponent: "10²" equals "10^2", not "102". Units of length
  and seconds may also be typed without the sign: "m²", "m^2" and "m2" are equal;
* punctuation is removed and whitespace collapsed, except the decimal point of
  a number: "3.14" stays one token, and ".5" is read as "0.5". The backtick of
  Markdown code counts as punctuation;
* a contraction stays one word, so the "d" of "I'd" and the "t" of "don't" are
  not words of their own. The possessive "'s" is split off: "Paris's" still
  holds the word "Paris";
* the English articles "a", "an" and "the" are removed, but only where they are
  used as articles: in front of another word. Markdown emphasis around them does
  not matter ("**The Louvre**"), and the one in "state-of-the-art" counts too;
* "=", "≈", the "~" of "~5", the degree sign and the percent sign are words of their own,
  so "x=5" equals "x = 5", "100°C" equals "100 °C" and both hold the number. The
  dollar signs of a formula ("$42$") and the tags <b>, <i> and the like are markup.

These rules keep wrong answers from comparing equal. The minus sign of a
negative number is kept, whichever dash it was typed with, also in front of a
currency ("-$5", "-US$5", "-USD 5"). So are the percent sign behind a number, the
slash of a fraction and the "#" of "C#". A letter that only looks like an article is
kept: the "A" in "Vitamin A", "Plan A", "U.S.A.", "A B", "A and B", "A is correct" and
"**A** wins", and an "A" at the end of a line. And a reference made up only of articles
or punctuation (the operator "%") is compared without removing them.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from typing import Any

from evalbench import regex_worker

Metric = Callable[[str, str], float]

# An article is only removed when another word follows it, so the answer label
# in "Vitamin A" stays. The word after it must not be a single letter ("A B"),
# and the article must stand alone, not inside "U.S.A.". Markdown emphasis may
# touch the article or the word: "**The Louvre**", "the _Louvre_".
_ARTICLES_RE = re.compile(
    r"""(?<![^\s"'(\[\u2018\u201c])      # at the start or after a space or an opening quote
        (?P<opened>[*_]{1,3}+["'(\[\u2018\u201c]?)?
        (?P<article>a|an|the)
        (?P<closed>[*_]{1,3}+)?
        (?P<space>\s+)
        (?=[*_]{0,3}+["'(\[\u2018\u201c]?[*_]{0,3}+   # the same may come before the word
           (?![^\W\d_][*_]*+(?!\w))       # not a single letter
           \w)""",
    re.IGNORECASE | re.VERBOSE,
)
# The article inside a hyphenated phrase, "state-of-the-art", which has to equal
# "state of the art". Whole words on both sides: "3-a-2" and "x-a-y" stay.
_HYPHENATED_ARTICLE_RE = re.compile(
    r"(?<=[^\W\d_]{2}[-\u2010\u2011])(?P<article>a|an|the)[-\u2010\u2011](?=[^\W\d_]{2})",
    re.IGNORECASE,
)
# Words that never follow the article "a", so the "a" in front of them is a label:
# "A and B", "A is larger", "A because ...". Most start with a vowel, where the
# article would be "an". Not here: words that are nouns as well ("a can", "a will") and
# those of "a for loop", "a NOR gate" or "a VS Code window". "A to-do" and "a has-been" are
# articles.
_AFTER_LABEL_RE = re.compile(
    r"""[*_"'(\[\u2018\u201c]*+
        (?:(?:is|are|was|were|has|had|have|does|did)(?:n['\u2019]t)?
           |and|or|but|because|than|as|at|if|in|of|on|also|only|alone|equals|versus)
        (?![\w'\u2019]|[-\u2010\u2011]\w)""",
    re.IGNORECASE | re.VERBOSE,
)
_OPENING = "\"'([\u2018\u201c"
_CLOSING = "\"')]\u2019\u201d*_"
_WHITESPACE_RE = re.compile(r"\s+")
_LINE_BREAK_RE = re.compile("[\n\r\u2028\u2029]")
# The apostrophe of "I'd", "we'll", "they're", "I've", "I'm" and "don't", straight
# or curly. Not that of "Paris's": a possessive is not part of the name.
_CONTRACTION_RE = re.compile(
    r"(?<=[^\W\d_])['\u2019](?=(?:d|ll|re|ve|m)(?![^\W_]))"
    r"|(?<=[^\W\d_]n)['\u2019](?=t(?![^\W_]))"
)
# Hyphen-like characters that people and models type for a minus sign: the
# hyphen, the Unicode hyphens and dashes (U+2010 to U+2015) and the minus sign.
_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
# A currency sign, perhaps with letters in front: "$", "us$", "r$", "hk$".
_CURRENCY = "$\u00a2-\u00a5\u20a0-\u20cf"
_CURRENCY_SIGN = rf"[a-z]{{0,3}}[{_CURRENCY}]"
# Common currency codes, written before the number as in "usd 5". Codes that are
# English words, such as "try" and "all", are not here.
_CURRENCY_CODE = (
    "usd|eur|gbp|jpy|cny|inr|chf|cad|aud|nzd|sek|nok|dkk|pln|czk|huf|ils|krw|brl|mxn|zar|"
    "sgd|hkd|twd|thb|idr|myr|vnd|aed|sar|egp|ngn|kes|uah|rub"
)
# A dash directly before a number, but not inside "2024-12", "covid-19" or "50%-60%".
_NEGATIVE_RE = re.compile(rf"(?<![\w)\]%\u00b0])[{_DASHES}](?=\.?\d)")
# A dash directly before an amount: "-$5", "-us$5", "-\u20ac 500", "-usd 5". Not inside
# "$3-$5", "3\u20ac-\u20ac5" or "sub-us$5", and not the bullet of "- $5".
_NEGATIVE_AMOUNT_RE = re.compile(
    rf"(?<![\w)\]{_CURRENCY}])[{_DASHES}](?P<currency>{_CURRENCY_SIGN}|{_CURRENCY_CODE})"
    r"(?P<space>[^\S\r\n]*)(?=\.?\d)"
)
# Not a punctuation character to Unicode, so it survives punctuation removal.
_MINUS_SIGN = "\u2212"
# "$-5", which is written "-$5" as well.
_MINUS_AFTER_CURRENCY_RE = re.compile(rf"(?<!\w)({_CURRENCY_SIGN}){_MINUS_SIGN}(?=\.?\d)")
# Invisible characters that models and copy-paste add: zero-width space,
# non-joiner and joiner, direction marks, word joiner, byte order mark and the
# soft hyphen.
_INVISIBLE_RE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
# "1,000" and "12,345,678": groups of exactly three digits, not "1,2" or "0.123,456".
# A comma after the number belongs to the sentence, unless a digit follows it.
_GROUPED_NUMBER_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?!\d|,\d)")
# The point of a decimal number: digits on both sides and no second point, so
# "3.14" but not the date "12.05.2024" and not the full stop in "It was 3.".
_DECIMAL_POINT_RE = re.compile(r"(?<![\d.])\d+(\.)\d+(?!\d|\.\d)")
# ".5": a point that starts a number. It is given its zero, or it would be
# removed as punctuation and ".5" would equal "5".
_LEADING_POINT_RE = re.compile(r"(?<![\w.])\.(?=\d+(?!\d|\.\d))")
# "½" and its relatives. NFKC spells them with a fraction slash (U+2044), which
# is read as the ordinary slash. A digit directly in front ("1½", also typed with
# a raised 1, the slash and a lowered 2) is set apart first, or NFKC would glue it
# to the numerator.
_RAISED_DIGITS = "\u00b9\u00b2\u00b3\u2070\u2074-\u2079"
_FRACTION_SLASH = "\u2044"
_FRACTION_RE = re.compile(
    rf"(?<=\d)(?=[\u00bc-\u00be\u2150-\u215e\u2189]|[{_RAISED_DIGITS}]+{_FRACTION_SLASH})"
)
# The exponent of "10²", "x³", "10⁻³", "2ⁿ", "(a+b)²", "[a+b]²" and "|x|²", also of a letter
# with an accent on it or of a letter or number in emphasis ("*x*²", "**10**²"), whose
# closing marks are dropped. NFKC would write "102". Not a charge ("Ca²⁺"), an ordinal
# ("2ⁿᵈ") or an isotope ("²³⁵U"): those are written "Ca2+", "2nd" and "235U".
_EXPONENT_RE = re.compile(
    rf"(?:(?:(?<=\d)|(?<=[*_][^\W\d_]))[*_]{{1,3}}+|(?<=[\w)\]}}|\u0300-\u036f]))"
    rf"(?<![{_RAISED_DIGITS}\u207f\u2071])([\u207a\u207b]?[{_RAISED_DIGITS}\u207f\u2071]++)"
    rf"(?![\u207a\u207b{_FRACTION_SLASH}\u02b0-\u02b8\u02e1-\u02e3\u1d2c-\u1d6a\u1d9b-\u1dbf])"
)
# "m²" and "m^2" are also typed "m2": units of length, and the second of "m/s²".
_UNIT_POWER_RE = re.compile(
    r"(?<![^\W\d])([mcdk\u03bc]?m|in|ft|yd|mi|s)\^([23])(?!\d|\.\d)"
)
# "x^{2}" and "10^{-3}", as in a formula, for "x^2" and "10^-3".
_BRACED_EXPONENT_RE = re.compile(rf"\^\{{([{_DASHES}]?\w+)\}}")
# The dollar signs around a formula: "$42$", "$$x = 5$$". As in Pandoc, nothing blank may
# stand inside next to them, so "$5 and $10" are two amounts. Nor may plain words
# stand inside, as in "$5 or even 10$", unless there is a command such as "\frac".
_FORMULA_RE = re.compile(
    r"(?<![\w$\\])(\${1,2}+)(?!\s)"
    r"(?=[^$\\\n]*+(?:\\|\$))(?:(?=[^$\\\n]*+\\)|(?![^$\n]*?\s[^\W\d_]{2}))"
    r"([^$\n]++)(?<!\s)\1(?![\w$])"
)
# HTML emphasis, read like that of Markdown if the tag is closed somewhere. "a<b>c" is not.
_EMPHASIS_TAGS = ("b", "strong", "i", "em", "u", "mark", "code")
_LINE_BREAK_TAG_RE = re.compile(r"<br\s{0,9}/?>", re.IGNORECASE)
# Comparisons typed with two characters. "x != 5" must not lose its "!", nor ">=5" its ">".
_NOT_EQUAL_RE = re.compile(r"!=+")
_AT_MOST_RE = re.compile(r"<=(?![=>])")
_AT_LEAST_RE = re.compile(r"(?<![=>-])>=(?![=>])")
# Symbols that are words of their own, with a blank around them or without: "x=5", "==",
# "≈5", "~5" and "~$5". Not the "=" of "+=", "=>" and the like, nor strikethrough.
_SYMBOL_RE = re.compile(
    rf"(?<![{_DASHES}<>!=+*/%&^|:])=++(?![<>])|\u2248|(?<!~)~(?=[{_CURRENCY}]?\.?\d)"
)
# A bar at the edge of a word, as in "|42|". The one in "yes|no" stays.
_BAR_RE = re.compile(r"(?<![\w)])\||\|(?![\w(])")
# "100°C", "100 °C" and "100° C". In "60° C) 90°" the "C" is a label.
_BEFORE_DEGREE_RE = re.compile(r"(?<=\d)(?=\u00b0)|(?<=\u00b0)(?=\d)")
_DEGREE_UNIT_RE = re.compile(r"\u00b0[^\S\r\n]{1,3}([cf])(?![\w)])")
# "50%", "50 %", "50\\%", "50 percent" and "a 50-percent share".
_PERCENT_RE = re.compile(
    r"(?<=\d)[^\S\r\n]{0,3}(?:\\?([%\u2030])|[-\u2010\u2011]?(?:per[ ]?cent|pct)(?!\w))"
)
# The first number of "50-60%" and "50 to 60%", which are also written "50%-60%".
_PERCENT_RANGE_RE = re.compile(
    rf"(?<![\w.,])(\d++(?:\.\d++)?+)(?=(?:[{_DASHES}]|\sto\s)\d++(?:\.\d++)?+ %)"
)
# The slash of "3/4" and "3 / 4", which is not "3-4". Not that of a date ("01/02/2027") or
# a season ("2026/27"), which are also written with hyphens.
_RATIO_RE = re.compile(
    r"(?<![\w./])(?<!/\s)\d{1,3}+(?:\.\d++)?+\s?(/)\s?\d++(?:\.\d++)?+(?!\s?/\s?\d|\.\d)"
)
# Punctuation that belongs to what stands in front of it: "50 %" and "C#". Not "#1".
_KEPT_MARK_RE = re.compile(r"(?<=\d )[%\u2030]|(?<=(?<!\w)[a-z])#(?![\w#])")


class MetricError(ValueError):
    """Raised for an unknown metric name or a reference a metric cannot use."""


def _starts_sentence(text: str, place: int) -> bool:
    """True if a sentence of ``text`` starts at ``place``, perhaps with an opening quote."""
    if place and text[place - 1] in _OPENING:
        place -= 1
    end = place
    while end and text[end - 1].isspace():
        end -= 1
    if end == 0:
        return True
    if end == place:
        return False
    while end and text[end - 1] in _CLOSING:
        end -= 1
    return end > 0 and text[end - 1] in ".!?:;"


def _strip_articles(text: str) -> str:
    """Remove "a", "an" and "the" where they are used as articles."""

    def replace(match: re.Match[str]) -> str:
        # A capital "A" in the middle of a sentence is a label ("Plan A is
        # best"), and so is a letter emphasised on its own ("**A** is correct") or
        # at the end of a line ("Answer: A" above an explanation).
        letter = match["article"]
        if letter in "Aa" and _AFTER_LABEL_RE.match(text, match.end()):
            return match[0]
        if letter == "A" and (
            _LINE_BREAK_RE.search(match["space"]) or not _starts_sentence(text, match.start())
        ):
            return match[0]
        if letter in "Aa" and match["opened"] and match["closed"]:
            return match[0]
        return " "

    def replace_hyphenated(match: re.Match[str]) -> str:
        return match[0] if match["article"] == "A" else ""

    return _HYPHENATED_ARTICLE_RE.sub(replace_hyphenated, _ARTICLES_RE.sub(replace, text))


def _sign_amount(match: re.Match[str]) -> str:
    """Write "-$5" with the minus sign in front, and "-$ 5" like "$ -5"."""
    if match["space"]:
        return f"{match['currency']}{match['space']}{_MINUS_SIGN}"
    return f"{_MINUS_SIGN}{match['currency']}"


def _drop_markup(text: str) -> str:
    """Write HTML emphasis and the dollar signs of a formula as Markdown emphasis."""
    if "<" in text:
        lowered = text.lower()
        for tag in _EMPHASIS_TAGS:
            if f"</{tag}>" in lowered:
                text = re.sub(f"</?{tag}>", "**", text, flags=re.IGNORECASE)
        text = _LINE_BREAK_TAG_RE.sub("\n", text)
    return _FORMULA_RE.sub(r"*\2*", text) if "$" in text else text


def _space_percent(match: re.Match[str]) -> str:
    """Set the percent sign apart, but leave the dash of "50%-60%" at it: that is no minus."""
    following = match.string[match.end() : match.end() + 1]
    return f" {match[1] or '%'}" + ("" if following in _DASHES else " ")


def _space_symbols(text: str) -> str:
    """Make "=", "≈", "~", the degree and the percent sign words of their own."""
    text = _NOT_EQUAL_RE.sub("\u2260", text)
    text = _AT_LEAST_RE.sub("\u2265", _AT_MOST_RE.sub("\u2264", text))
    text = _BAR_RE.sub(" | ", _SYMBOL_RE.sub(r" \g<0> ", text))
    text = _DEGREE_UNIT_RE.sub("\u00b0\\1", text)
    text = _BEFORE_DEGREE_RE.sub(" ", text)
    text = _PERCENT_RE.sub(_space_percent, text)
    return _PERCENT_RANGE_RE.sub(r"\1 %", text)


def _fold(text: str, *, articles: bool = False) -> str:
    """Unify Unicode forms and case, and mark the minus of negative numbers.

    With ``articles`` true, the English articles are removed as well. That is
    done here, before case folding, because a capital "A" inside a sentence is
    kept as a label.
    """
    text = _drop_markup(_INVISIBLE_RE.sub("", text))
    text = _FRACTION_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", _EXPONENT_RE.sub(r"^\1", text))
    text = _BRACED_EXPONENT_RE.sub(r"^\1", text.replace(_FRACTION_SLASH, "/"))
    if articles:
        text = _strip_articles(text)
    # Case folding can undo the normal form ("ẞ" to "ss" is fine, but some
    # folds produce decomposed letters), so normalise once more afterwards.
    text = unicodedata.normalize("NFKC", text.casefold())
    text = _GROUPED_NUMBER_RE.sub(lambda match: match[0].replace(",", ""), text)
    text = _space_symbols(_UNIT_POWER_RE.sub(r"\1\2", text))
    text = _NEGATIVE_RE.sub(_MINUS_SIGN, text)
    text = _NEGATIVE_AMOUNT_RE.sub(_sign_amount, text)
    text = _MINUS_AFTER_CURRENCY_RE.sub(rf"{_MINUS_SIGN}\1", text)
    return _LEADING_POINT_RE.sub("0.", text)


def _is_punctuation(char: str) -> bool:
    """True for Unicode punctuation and for the backtick.

    The backtick is a symbol to Unicode, but in model output it is Markdown
    that marks code, as in "run `make test`", and carries no meaning of its own.
    """
    return char == "`" or unicodedata.category(char).startswith("P")


def _strip_punctuation(text: str) -> str:
    """Replace punctuation by spaces, but not where it is part of a number or a word.

    Kept are decimal points, the apostrophe of "don't", the percent sign behind a
    number, the slash of a fraction (as a word of its own) and the "#" of "C#".
    """
    text = _CONTRACTION_RE.sub("'", text)
    text = _RATIO_RE.sub(lambda match: " / ".join(re.split(r"\s?/\s?", match[0])), text)
    kept = {match.start(1) for match in _DECIMAL_POINT_RE.finditer(text)}
    kept.update(match.start(1) for match in _RATIO_RE.finditer(text))
    for pattern in (_CONTRACTION_RE, _KEPT_MARK_RE):
        kept.update(match.start() for match in pattern.finditer(text))
    return "".join(
        " " if _is_punctuation(char) and place not in kept else char
        for place, char in enumerate(text)
    )


def normalize(text: str) -> str:
    """Fold case and Unicode forms, strip punctuation and articles, collapse whitespace.

    Composed and decomposed accents compare equal. The minus sign of a negative
    number is kept, as U+2212.
    """
    return _WHITESPACE_RE.sub(" ", _strip_punctuation(_fold(text, articles=True))).strip()


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


def _tokens_with_articles(text: str) -> list[str]:
    return _strip_punctuation(_fold(text)).split()


def _tokens_with_punctuation(text: str) -> list[str]:
    """Split into words, with every punctuation character as its own token."""
    return "".join(
        f" {char} " if _is_punctuation(char) else char for char in _fold(text)
    ).split()


def _token_pair(prediction: str, reference: str) -> tuple[list[str], list[str]]:
    """Tokenise both texts the same way, without erasing the whole reference.

    Full normalisation is used unless it leaves nothing of the reference. Then
    articles, and if need be punctuation, are kept on both sides. Otherwise the
    reference "A" would equal an empty prediction.
    """
    for tokenize in (_tokens, _tokens_with_articles, _tokens_with_punctuation):
        expected = tokenize(reference)
        if expected:
            return tokenize(prediction), expected
    return _tokens_with_punctuation(prediction), []


def exact_match(prediction: str, reference: str) -> float:
    """1.0 if the normalised prediction equals the normalised reference."""
    predicted, expected = _token_pair(prediction, reference)
    return 1.0 if predicted == expected else 0.0


def contains(prediction: str, reference: str) -> float:
    """1.0 if the normalised reference appears as a token run in the prediction.

    Matching is on whole tokens, so the reference "cat" is not found in
    "concatenate". An empty reference never matches.
    """
    haystack, needle = _token_pair(prediction, reference)
    if not needle:
        return 0.0
    width = len(needle)
    label = _may_start_with_label(reference, needle)
    for start in range(len(haystack) - width + 1):
        if haystack[start : start + width] == needle and not (
            label and start and _is_letter(haystack[start - 1]) and haystack[start - 1] not in "as"
        ):
            return 1.0
    return 0.0


def _is_letter(token: str) -> bool:
    return len(token) == 1 and token.isalpha()


def _may_start_with_label(reference: str, needle: Sequence[str]) -> bool:
    """True if "A" was removed from the start of a reference that names another letter.

    "A beats B" may be about the labels A and B. Without its "A" it would be found
    in "C beats B", so the letter in front of a match has to be looked at. The "s" of
    "Ann's" is not a label.
    """
    return (
        needle[0] != "a"
        and any(_is_letter(token) for token in needle)
        and _tokens_with_articles(reference)[:1] == ["a"]
    )


# Limits of the regular expression guard. See :func:`compile_pattern`.
MAX_PATTERN_LENGTH = 1000
#: Seconds one ``regex_match`` search may take before it is stopped.
DEFAULT_REGEX_TIMEOUT = 2.0
#: Longest time limit that can be set, in seconds (one day). Far larger numbers
#: cannot be waited for on every platform.
MAX_REGEX_TIMEOUT = 86400.0
_REGEX_FLAGS = re.IGNORECASE | re.DOTALL
_regex_timeout: float | None = DEFAULT_REGEX_TIMEOUT


def set_regex_timeout(seconds: float | None) -> None:
    """Set the time limit of one ``regex_match`` search, for the whole process.

    ``None`` or ``0`` switches the limit off: the search then runs in this
    process, faster, and a runaway pattern can hang the run.

    Raises:
        ValueError: if ``seconds`` is negative, not a finite number or above
            :data:`MAX_REGEX_TIMEOUT`.
    """
    global _regex_timeout
    if seconds is None or seconds == 0:
        _regex_timeout = None
        return
    if not math.isfinite(seconds) or seconds < 0 or seconds > MAX_REGEX_TIMEOUT:
        raise ValueError(
            "the regex timeout must be 0 or a positive number of seconds up to "
            f"{MAX_REGEX_TIMEOUT:g}, not {seconds}"
        )
    _regex_timeout = float(seconds)


def get_regex_timeout() -> float | None:
    """The time limit of one ``regex_match`` search in seconds, or ``None`` if there is none."""
    return _regex_timeout


_OPEN_ENDED_REPEAT = 10
_REPEATS = {"MAX_REPEAT", "MIN_REPEAT"}


def _parse_pattern(pattern: str, flags: int) -> Any:
    """Parse ``pattern`` with the standard library's own regex parser."""
    try:
        from re import _parser as parser  # type: ignore[attr-defined]
    except ImportError:  # pragma: no cover - Python before 3.11
        import sre_parse as parser  # type: ignore[no-redef]
    return parser.parse(pattern, flags)


def _children(value: Any) -> Iterator[Any]:
    """Every sub-pattern (a sequence of ``(op, argument)`` items) inside ``value``."""
    if hasattr(value, "data") and hasattr(value, "getwidth"):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _children(item)


def _is_open_ended(item: Any) -> bool:
    operator, argument = item
    return str(operator) in _REPEATS and argument[1] > _OPEN_ENDED_REPEAT


def _can_be_empty(item: Any, parsed: Any) -> bool:
    return bool(type(parsed)(parsed.state, [item]).getwidth()[0] == 0)


def _holds_open_repeat(item: Any) -> bool:
    """True if ``item`` is an open-ended repeat, possibly wrapped in groups or branches."""
    if _is_open_ended(item):
        return True
    operator, argument = item
    if str(operator) in {"SUBPATTERN", "BRANCH"}:
        return any(
            _holds_open_repeat(inner) for child in _children(argument) for inner in child.data
        )
    return False


def _ambiguous_body(body: Any, parsed: Any) -> bool:
    r"""True if the body of a repeat can match the same text in many ways.

    That is the case when the body holds another open-ended repeat and
    everything beside it can match nothing: ``(a+)+``, ``(a*b?)*``,
    ``(a+|b)+``. A required separator, as in ``(\d+,)*``, makes it safe.
    """
    items = list(body.data)
    while len(items) == 1 and str(items[0][0]) == "SUBPATTERN":
        items = list(items[0][1][3].data)
    if len(items) == 1 and str(items[0][0]) == "BRANCH":
        return any(_ambiguous_body(branch, parsed) for branch in items[0][1][1])
    for index, item in enumerate(items):
        if _holds_open_repeat(item) and all(
            _can_be_empty(other, parsed) for place, other in enumerate(items) if place != index
        ):
            return True
    return False


def _has_nested_repeat(subpattern: Any, parsed: Any) -> bool:
    for item in subpattern.data:
        argument = item[1]
        if _is_open_ended(item) and _ambiguous_body(argument[2], parsed):
            return True
        if any(_has_nested_repeat(child, parsed) for child in _children(argument)):
            return True
    return False


@lru_cache(maxsize=1024)
def compile_pattern(reference: str) -> re.Pattern[str]:
    r"""Compile a ``regex_match`` reference, refusing patterns that can hang a run.

    Python's regex engine backtracks, so a pattern such as ``(a+)+$`` takes
    time that doubles with every extra character of a non-matching output.
    Two checks guard against that:

    * the pattern is at most :data:`MAX_PATTERN_LENGTH` characters long;
    * a repeat (``*``, ``+``, ``{n,}`` or ``{n,m}`` with m over 10) must not
      wrap another such repeat unless something required separates the
      rounds. ``(a+)+`` and ``(\w+\s?)*`` are refused; ``(\d+,)*\d+`` is fine.

    This catches the common exponential shapes before a run starts. It is not
    a proof: overlapping alternatives such as ``(a|aa)+`` and patterns like
    ``(.*a){20}`` get through. Those are stopped by the time limit in
    :func:`regex_match`.

    Raises:
        MetricError: if ``reference`` is not a valid regular expression or is
            refused by the guard.
    """
    if len(reference) > MAX_PATTERN_LENGTH:
        raise MetricError(
            f"regular expression is {len(reference)} characters long "
            f"(the limit is {MAX_PATTERN_LENGTH})"
        )
    flags = _REGEX_FLAGS
    try:
        pattern = re.compile(reference, flags)
        parsed = _parse_pattern(reference, flags)
    except (re.error, ValueError, RecursionError, OverflowError) as exc:
        # ValueError: conflicting inline flags such as "(?a)(?u)".
        raise MetricError(f"invalid regular expression {reference!r}: {exc}") from exc
    if _has_nested_repeat(parsed, parsed):
        raise MetricError(
            f"unsafe regular expression {reference!r}: a repeat inside a repeat "
            "can take exponential time (see 'regex_match' in the README)"
        )
    return pattern


def regex_match(prediction: str, reference: str) -> float:
    """1.0 if ``reference``, read as a regular expression, matches in the prediction.

    The search is case-insensitive and runs on the raw prediction, not the
    normalised one. Use ``^`` and ``$`` in the pattern to require a full match.

    The search runs in a helper process (see :mod:`evalbench.regex_worker`) and
    is stopped after the time limit set with :func:`set_regex_timeout`,
    :data:`DEFAULT_REGEX_TIMEOUT` seconds unless changed. With the limit
    switched off it runs in this process.

    Raises:
        MetricError: if ``reference`` is not a valid regular expression, is one
            that :func:`compile_pattern` refuses as unsafe, or the search ran
            out of time.
    """
    pattern = compile_pattern(reference)
    timeout = _regex_timeout
    if timeout is None:
        return 1.0 if pattern.search(prediction) else 0.0
    try:
        found = regex_worker.search(reference, int(_REGEX_FLAGS), prediction, timeout)
    except regex_worker.RegexTimeoutError:
        raise MetricError(
            f"regex_match gave up after {timeout:g} s: the pattern {reference!r} backtracks "
            "too much on this output (see 'regex_match has a time limit' in the README)"
        ) from None
    except regex_worker.RegexWorkerError as exc:
        raise MetricError(
            f"regex_match could not run with a time limit ({exc}); "
            "--regex-timeout 0 runs it without one"
        ) from exc
    return 1.0 if found else 0.0


def _f_measure(overlap: int, prediction_length: int, reference_length: int) -> float:
    if prediction_length == 0 and reference_length == 0:
        return 1.0
    if overlap == 0:
        return 0.0
    precision = overlap / prediction_length
    recall = overlap / reference_length
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall, ignoring token order.

    Tokens are counted as a multiset, so a word repeated in the prediction only
    earns credit as many times as it appears in the reference.
    """
    predicted, expected = _token_pair(prediction, reference)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return _f_measure(overlap, len(predicted), len(expected))


def lcs_length(first: Sequence[str], second: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token sequences.

    Uses the standard dynamic programme with two rows, so memory is
    proportional to the shorter sequence.
    """
    if len(first) < len(second):
        first, second = second, first
    previous = [0] * (len(second) + 1)
    for item in first:
        current = [0]
        for column, other in enumerate(second, start=1):
            if item == other:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[column - 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1: token overlap measured by the longest common subsequence.

    Unlike :func:`token_f1`, word order matters. Precision and recall are
    weighted equally (beta = 1).
    """
    predicted, expected = _token_pair(prediction, reference)
    return _f_measure(lcs_length(predicted, expected), len(predicted), len(expected))


def llm_judge(prediction: str, reference: str) -> float:
    """Placeholder for the ``llm_judge`` metric, which needs a configured judge.

    The metric itself is an :class:`evalbench.judge.Judge` object. Pass one to
    :func:`resolve_metrics` and it takes this function's place.

    Raises:
        MetricError: always.
    """
    raise MetricError(
        "llm_judge needs a judge: pass judge=... to resolve_metrics (see evalbench.judge)"
    )


#: The metric that is computed by a model, not by a function of the two texts.
JUDGE_METRIC = "llm_judge"

METRICS: dict[str, Metric] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
    "rouge_l": rouge_l,
    "regex_match": regex_match,
    "contains": contains,
    JUDGE_METRIC: llm_judge,
}


def resolve_metrics(names: Sequence[str], judge: Metric | None = None) -> dict[str, Metric]:
    """Look up metric functions by name, preserving order and dropping repeats.

    ``judge`` is the :class:`evalbench.judge.Judge` that stands for the name
    ``llm_judge``. Without one, that name is an error.

    Raises:
        MetricError: if no names are given, a name is not registered, or
            ``llm_judge`` is named and no judge is given.
    """
    resolved: dict[str, Metric] = {}
    for name in names:
        if name not in METRICS:
            known = ", ".join(sorted(METRICS))
            raise MetricError(f"unknown metric '{name}' (available: {known})")
        if name == JUDGE_METRIC:
            if judge is None:
                raise MetricError(
                    "the llm_judge metric needs a judge; on the command line it is set up "
                    "from the --judge-... options, in Python pass judge=Judge(...)"
                )
            resolved[name] = judge
            continue
        resolved[name] = METRICS[name]
    if not resolved:
        raise MetricError("at least one metric is required")
    return resolved


def validate_reference(metric_name: str, reference: str) -> None:
    """Check that ``reference`` is usable by the metric, without scoring anything.

    Only ``regex_match`` has references that can be wrong: the pattern must
    compile and pass the guard in :func:`compile_pattern`.

    Raises:
        MetricError: if the metric cannot use the reference.
    """
    if metric_name == "regex_match":
        compile_pattern(reference)


def score(metric: Metric, prediction: str, references: Sequence[str]) -> float:
    """Score ``prediction`` against each reference and return the best result."""
    return max(metric(prediction, reference) for reference in references)
