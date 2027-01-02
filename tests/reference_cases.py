"""Hand-checked reference cases for the metrics. All of it is synthetic.

These were written by hand from the definitions, before the code was run on
them, and are scored by ``scripts/measure_quality.py`` and by
``tests/test_reference_cases.py``. They were written alongside the tool by the
same author, so they are a check on the arithmetic and on the documented rules,
not an independent benchmark.

Definitions used
----------------

Token F1 (the SQuAD answer metric, Rajpurkar et al. 2016). With the prediction
and the reference as bags of tokens::

    overlap   = sum over tokens of min(count in prediction, count in reference)
    precision = overlap / number of prediction tokens
    recall    = overlap / number of reference tokens
    F1        = 2 * precision * recall / (precision + recall)

    F1 = 0 when overlap is 0; F1 = 1 when both texts are empty.

ROUGE-L (Lin 2004, sentence level, beta = 1). With LCS the length of the
longest common subsequence of the two token sequences::

    precision = LCS / number of prediction tokens
    recall    = LCS / number of reference tokens
    F         = 2 * precision * recall / (precision + recall)

Tokens are what the tool's documented normalisation leaves: lower case, no
punctuation, no articles in front of a word. Most cases are written in lower
case without articles so that the arithmetic is the only thing under test.

Each case is ``(prediction, reference, expected score as a fraction)``.
"""

from __future__ import annotations

from fractions import Fraction as F

TOKEN_F1_CASES: list[tuple[str, str, F]] = [
    # 1 token each, the same one. overlap 1, P = 1/1, R = 1/1, F1 = 1.
    ("paris", "paris", F(1)),
    # No token in common. overlap 0, so F1 = 0.
    ("london", "paris", F(0)),
    # "the" is dropped: [capital of japan is tokyo] (5) against [tokyo] (1).
    # overlap 1, P = 1/5, R = 1. F1 = 2 * 1/5 * 1 / (6/5) = (2/5) / (6/5) = 1/3.
    ("the capital of japan is tokyo", "tokyo", F(1, 3)),
    # 6 tokens against 3, all 3 found. P = 3/6, R = 1. F1 = 1 / (3/2) = 2/3.
    ("water boils at 100 degrees celsius", "100 degrees celsius", F(2, 3)),
    # [2 3 and 5] against [2 3 5]. overlap 3, P = 3/4, R = 1.
    # F1 = (6/4) / (7/4) = 6/7.
    ("2 3 and 5", "2 3 5", F(6, 7)),
    # overlap 2, P = 2/3, R = 1. F1 = (4/3) / (5/3) = 4/5.
    ("new york city", "new york", F(4, 5)),
    # The same pair the other way round: P = 1, R = 2/3. F1 = 4/5.
    ("new york", "new york city", F(4, 5)),
    # A repeated word earns credit once: overlap min(3, 1) = 1.
    # P = 1/3, R = 1. F1 = (2/3) / (4/3) = 1/2.
    ("red red red", "red", F(1, 2)),
    # The other way round: P = 1, R = 1/3. F1 = 1/2.
    ("red", "red red red", F(1, 2)),
    # red: min(2, 1) = 1. blue: min(1, 2) = 1. overlap 2, P = R = 2/3. F1 = 2/3.
    ("red red blue", "red blue blue", F(2, 3)),
    # Order is ignored: overlap 2 of 2. F1 = 1.
    ("blue red", "red blue", F(1)),
    # Shared: sat, on. overlap 2, P = 2/4, R = 2/4. F1 = 1/2.
    ("cat sat on mat", "dog sat on log", F(1, 2)),
    # overlap 1, P = 1/5, R = 1. F1 = (2/5) / (6/5) = 1/3.
    ("one two three four five", "five", F(1, 3)),
    # Nothing shared.
    ("alpha beta", "gamma delta", F(0)),
    # Both empty: defined as 1.
    ("", "", F(1)),
    # One side empty: overlap 0, F1 = 0.
    ("", "paris", F(0)),
    ("paris", "", F(0)),
    # Prediction: to x2, be x2, or, not (6 tokens). Reference: to, be (2).
    # overlap min(2,1) + min(2,1) = 2. P = 2/6, R = 1. F1 = (2/3) / (4/3) = 1/2.
    ("to be or not to be", "to be", F(1, 2)),
    # Shared: three. overlap 1, P = 1/3, R = 1/4.
    # F1 = 2 * (1/12) / (7/12) = 2/7.
    ("one two three", "three four five six", F(2, 7)),
    # overlap 2, P = 2/4, R = 1. F1 = 1 / (3/2) = 2/3.
    ("w x y z", "x y", F(2, 3)),
    # Case and the full stop are normalised away: identical, F1 = 1.
    ("Jane Austen.", "jane austen", F(1)),
    # "1,000" is read as 1000: [it is 1000 metres] against [1000 metres].
    # overlap 2, P = 2/4, R = 1. F1 = 2/3.
    ("It is 1,000 metres", "1000 metres", F(2, 3)),
    # yes: min(2, 1) = 1. no: min(1, 2) = 1. overlap 2, P = R = 2/3. F1 = 2/3.
    ("yes yes no", "yes no no", F(2, 3)),
    # The same four words in reverse: overlap 4 of 4. F1 = 1.
    ("north south east west", "west east south north", F(1)),
    # Shared: x, y. overlap 2, P = 2/3, R = 2/7.
    # F1 = 2 * (4/21) / (14/21 + 6/21) = (8/21) / (20/21) = 2/5.
    ("x y z", "p q x r s y t", F(2, 5)),
]

ROUGE_L_CASES: list[tuple[str, str, F]] = [
    # Identical: LCS 3 of 3. F = 1.
    ("cat sat down", "cat sat down", F(1)),
    # Nothing shared: LCS 0. F = 0.
    ("alpha beta", "gamma delta", F(0)),
    # Same words, other order: the LCS is one word. P = R = 1/2. F = 1/2.
    # (Token F1 gives 1 here; this is the difference between the two.)
    ("blue red", "red blue", F(1, 2)),
    # "the" is dropped. LCS 1, P = 1/5, R = 1. F = (2/5) / (6/5) = 1/3.
    ("the capital of japan is tokyo", "tokyo", F(1, 3)),
    # LCS "100 degrees celsius" = 3. P = 3/6, R = 1. F = 2/3.
    ("water boils at 100 degrees celsius", "100 degrees celsius", F(2, 3)),
    # LCS "2 3 5" = 3. P = 3/4, R = 1. F = 6/7.
    ("2 3 and 5", "2 3 5", F(6, 7)),
    # Lin's own example, S1 against the reference. In the paper the LCS is
    # "police the gunman" (3 of 4 words, 0.75). This tool drops the article
    # first: [police kill gunman] against [police killed gunman]. LCS "police
    # gunman" = 2, P = R = 2/3. F = 2/3.
    ("police kill the gunman", "police killed the gunman", F(2, 3)),
    # Lin's S2. Without the article: [gunman kill police] against [police
    # killed gunman]. No two shared words keep their order, so LCS 1.
    # P = R = 1/3. F = 1/3.
    ("the gunman kill police", "police killed the gunman", F(1, 3)),
    # LCS "one two four" (or "one three four") = 3. P = R = 3/4. F = 3/4.
    ("one two three four", "one three two four", F(3, 4)),
    # Fully reversed: any single word, LCS 1. P = R = 1/4. F = 1/4.
    ("four three two one", "one two three four", F(1, 4)),
    # LCS "x y" = 2. P = 2/3, R = 2/7. F = (8/21) / (20/21) = 2/5.
    ("x y z", "p q x r s y t", F(2, 5)),
    # LCS 1. P = 1/3, R = 1. F = 1/2.
    ("red red red", "red", F(1, 2)),
    # LCS "to be" = 2. P = 2/6, R = 1. F = 1/2.
    ("to be or not to be", "to be", F(1, 2)),
    # "be to" is a subsequence of "to BE or not TO be": LCS 2.
    # P = 1, R = 2/6. F = (2/3) / (4/3) = 1/2.
    ("be to", "to be or not to be", F(1, 2)),
    # Both empty: defined as 1. One side empty: 0.
    ("", "", F(1)),
    ("", "paris", F(0)),
    ("paris", "", F(0)),
    # LCS "sat on" = 2. P = R = 2/4. F = 1/2.
    ("cat sat on mat", "dog sat on log", F(1, 2)),
    # Positions in the reference [cat sat on mat]: on = 3rd, sat = 2nd, cat =
    # 1st, mat = 4th. The first three run backwards, so at most one of them
    # can be kept, plus "mat": LCS 2. P = R = 2/4. F = 1/2. (Token F1 gives 1.)
    ("on sat cat mat", "cat sat on mat", F(1, 2)),
    # LCS "three" = 1. P = 1/3, R = 1/4. F = (2/12) / (7/12) = 2/7.
    ("one two three", "three four five six", F(2, 7)),
    # LCS "alpha gamma" = 2. P = 2/4, R = 1. F = 2/3.
    ("alpha beta gamma delta", "alpha gamma", F(2, 3)),
    # In the reference alpha comes before gamma, here after: LCS 1.
    # P = 1/2, R = 1/4. F = 2 * (1/8) / (3/4) = 1/3.
    ("gamma alpha", "alpha beta gamma delta", F(1, 3)),
    # LCS "m n m" (or "n m n") = 3. P = R = 3/4. F = 3/4.
    ("m n m n", "n m n m", F(3, 4)),
    # Case and the full stop are normalised away: identical. F = 1.
    ("Jane Austen.", "jane austen", F(1)),
    # Only one of "five" and "four" can be kept in order: LCS 1.
    # P = 1/2, R = 1/5. F = 2 * (1/10) / (7/10) = 2/7.
    ("five four", "one two three four five", F(2, 7)),
]

# Answer pairs for ``exact_match``: (prediction, reference, should they match?).
# The third value is what a careful human grader would say, not what the tool
# does. Where the two differ the pair is also listed in KNOWN_DISAGREEMENTS
# with the reason.
NORMALISATION_PAIRS: list[tuple[str, str, bool]] = [
    # --- should match -------------------------------------------------------
    ("Paris", "paris", True),  # case
    ("PARIS", "paris", True),
    ("Paris.", "Paris", True),  # trailing punctuation
    ("Paris,", "Paris", True),
    ("(Paris)", "Paris", True),
    ('"Mars"', "Mars", True),  # straight quotes
    ("\u2018Mars\u2019", "Mars", True),  # curly quotes
    ("Jane Austen!", "jane austen", True),
    ("the Eiffel Tower", "Eiffel Tower", True),  # articles
    ("an apple", "apple", True),
    ("A cat", "cat", True),
    ("an hour", "hour", True),
    ("The answer is the Nile", "answer is Nile", True),
    ("the", "The", True),  # an article on its own is still an answer
    ("  Tokyo  ", "Tokyo", True),  # whitespace
    ("New\nYork", "New York", True),
    ("New\r\nYork", "New York", True),  # Windows line ending
    ("New\tYork", "New  York", True),
    ("1,000", "1000", True),  # digit groups
    ("12,345,678", "12345678", True),
    ("1,000 metres", "1000 metres", True),
    ("$1,000", "$1000", True),
    ("-1,000", "-1000", True),
    ("1,000.50", "1000.50", True),
    ("\uff14\uff12", "42", True),  # fullwidth digits
    ("\uff46\uff55\uff4c\uff4c", "full", True),  # fullwidth letters
    ("\ufb01sh", "fish", True),  # the "fi" ligature
    ("\u2163", "IV", True),  # the Roman numeral four as one character
    ("STRASSE", "stra\u00dfe", True),  # case folding
    ("ISTANBUL", "istanbul", True),
    ("\u00c5ngstr\u00f6m", "\u00e5ngstr\u00f6m", True),
    ("caf\u00e9", "cafe\u0301", True),  # composed and decomposed accent
    ("Tok\u200byo", "Tokyo", True),  # zero-width space
    ("\ufeffParis", "Paris", True),  # byte order mark
    ("co\u00adoperate", "cooperate", True),  # soft hyphen
    ("\u20135", "-5", True),  # en dash as a minus sign
    ("\u22125", "-5", True),  # the Unicode minus sign
    ("It's", "it\u2019s", True),  # straight and curly apostrophe
    ("100%", "100 %", True),
    ("Yes.", "yes", True),
    ("3.14", "3.14", True),
    ("U.S.A.", "USA", True),  # see KNOWN_DISAGREEMENTS
    ("1 000", "1000", True),  # see KNOWN_DISAGREEMENTS
    ("\u00bd", "1/2", True),  # the fraction as one character; missed until 0.3.0
    ("$-5", "-$5", True),  # the sign of an amount; missed until 0.6.0
    ("$3-$5", "$3 - $5", True),  # a range, not a sign
    ("1,000, 2,000", "1000, 2000", True),  # a comma after a number; missed until 0.6.0
    ("The\nLouvre", "Louvre", True),  # an article before a line break
    ("10\u2079", "10^9", True),  # a raised exponent; missed until 0.6.1
    ("m\u00b2", "m2", True),  # square metres, as they are often typed
    ("don\u2019t", "don't", True),
    ("100\u00b0C", "100 \u00b0C", True),  # a degree sign at the number; missed until 0.6.2
    ("x=5", "x = 5", True),  # an equals sign without spaces; missed until 0.6.2
    ("$42$", "42", True),  # the dollar signs of a formula; missed until 0.6.2
    ("50 percent", "50%", True),  # missed until 0.6.2
    # --- should not match ---------------------------------------------------
    ("Paris", "London", False),
    ("Tokyo", "Tokio", False),
    ("Paris France", "Paris", False),
    ("not Paris", "Paris", False),
    ("Paris", "", False),
    ("cat", "concatenate", False),
    ("-5", "5", False),  # the sign of a number
    ("5", "-5", False),
    ("\u20135", "5", False),
    ("\u22125", "5", False),
    ("Vitamin", "Vitamin A", False),  # a letter that looks like an article
    ("Plan", "Plan A", False),
    ("U.S.", "U.S.A.", False),
    ("B", "A B", False),
    ("Mr.", "Mr. A", False),
    ("a", "an", False),
    ("", "A", False),  # a reference that is only an article or punctuation
    ("", "%", False),
    ("+", "%", False),
    ("1,2", "12", False),  # a comma that is not a digit group
    ("1000", "1,00", False),
    ("1,000", "1", False),
    ("1,000,000", "1000", False),
    ("3.14", "314", False),  # decimals
    ("1.5", "15", False),
    ("0.5", "5", False),
    ("12", "1 2", False),
    ("1/2", "12", False),
    ("x^2", "x2", False),
    ("3.14", "3 14", False),  # matched until 0.3.0
    (".5", "5", False),  # matched until 0.3.0
    ("A is correct", "is correct", False),  # a label; matched until 0.6.2
    ("-$5", "$5", False),  # matched until 0.6.0
    ("A\nIt rained.", "It rained.", False),  # a label on its own line; matched until 0.6.0
    ("I'd", "I, D", False),  # a contraction is not two words; matched until 0.6.0
    ("1,000, 2,000", "1, 2", False),
    ("-US$5", "US$5", False),  # letters before the currency sign; matched until 0.6.1
    ("-\u20ac 500", "\u20ac 500", False),  # a space after it; matched until 0.6.1
    ("10\u00b2", "102", False),  # ten squared; matched until 0.6.1
    ("C++", "C", False),  # "+" is a symbol, not punctuation, and is kept
    ("$5", "5", False),  # an amount is not a bare number
    (">5", "5", False),  # nor is a limit
    ("C#", "C", False),  # matched until 0.6.2
    ("50", "50%", False),  # matched until 0.6.2
    ("3-4", "3/4", False),  # a range and a fraction; matched until 0.6.2
    ("x != 5", "x = 5", False),  # matched until 0.6.2
]

# Pairs where the tool's answer differs from the human one, and why. These are
# limits of the normalisation, listed in the README.
KNOWN_DISAGREEMENTS: dict[tuple[str, str], str] = {
    ("U.S.A.", "USA"): (
        "punctuation becomes a space, so the abbreviation is three tokens and 'USA' is one"
    ),
    ("1 000", "1000"): "only the comma is known as a digit-group separator",
}

# The first measurement, on the 0.2.0 rules, also disagreed on these three.
# They were bugs and are fixed in 0.3.0: a decimal point is kept, and the
# fraction slash inside a character such as "\u00bd" is read as "/".
FIXED_IN_0_3_0: list[tuple[str, str]] = [("3.14", "3 14"), (".5", "5"), ("\u00bd", "1/2")]

# Added with 0.6.0 for bugs found in other ways; all earlier rules got them wrong.
FIXED_IN_0_6_0: list[tuple[str, str]] = [
    ("$-5", "-$5"),
    ("1,000, 2,000", "1000, 2000"),
    ("-$5", "$5"),
    ("A\nIt rained.", "It rained."),
    ("I'd", "I, D"),
]

# Added with 0.6.1; all earlier rules got these wrong as well.
FIXED_IN_0_6_1: list[tuple[str, str]] = [
    ("10\u2079", "10^9"),
    ("-US$5", "US$5"),
    ("-\u20ac 500", "\u20ac 500"),
    ("10\u00b2", "102"),
]

# Fixed in 0.6.2; all earlier rules got these wrong as well. The first was listed as a limit.
FIXED_IN_0_6_2: list[tuple[str, str]] = [
    ("A is correct", "is correct"),
    ("100\u00b0C", "100 \u00b0C"),
    ("x=5", "x = 5"),
    ("$42$", "42"),
    ("50 percent", "50%"),
    ("C#", "C"),
    ("50", "50%"),
    ("3-4", "3/4"),
    ("x != 5", "x = 5"),
]
