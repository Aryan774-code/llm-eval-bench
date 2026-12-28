from __future__ import annotations

import pytest

from evalbench.bootstrap import Interval, bootstrap_means
from evalbench.dataset import Example
from evalbench.metrics import resolve_metrics
from evalbench.models import EchoModel
from evalbench.runner import run_eval

MIXED = [1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.25, 1.0, 0.0, 1.0]


def test_known_interval_for_a_fixed_seed():
    # Pinned so that a change of Python version or algorithm cannot shift
    # intervals unnoticed.
    interval = bootstrap_means({"m": MIXED}, seed=0).intervals["m"]
    assert interval is not None
    assert (interval.low, interval.high) == (0.3, 0.85)


def test_same_seed_repeats_and_another_seed_differs():
    first = bootstrap_means({"m": MIXED}, seed=1, resamples=200)
    assert first == bootstrap_means({"m": MIXED}, seed=1, resamples=200)
    others = [bootstrap_means({"m": MIXED}, seed=s, resamples=200).intervals for s in range(2, 8)]
    assert any(other != first.intervals for other in others)


def test_interval_brackets_the_mean_and_stays_in_range():
    interval = bootstrap_means({"m": MIXED}).intervals["m"]
    assert interval is not None
    assert 0.0 <= interval.low < sum(MIXED) / len(MIXED) < interval.high <= 1.0


def test_interval_width_matches_the_normal_approximation():
    # 400 coin flips: standard error sqrt(0.25 / 400) = 0.025, so 95% is about +-0.049.
    interval = bootstrap_means({"m": [0.0, 1.0] * 200}).intervals["m"]
    assert interval is not None
    assert interval.low == pytest.approx(0.451, abs=0.01)
    assert interval.high == pytest.approx(0.549, abs=0.01)


def test_higher_confidence_gives_a_wider_interval():
    narrow = bootstrap_means({"m": MIXED}, confidence=0.5).intervals["m"]
    wide = bootstrap_means({"m": MIXED}, confidence=0.99).intervals["m"]
    assert narrow is not None and wide is not None
    assert wide.low < narrow.low < narrow.high < wide.high


@pytest.mark.parametrize("scores", [[], [1.0]])
def test_fewer_than_two_scores_have_no_interval(scores: list[float]):
    result = bootstrap_means({"m": scores})
    assert result.intervals == {"m": None}
    assert result.to_dict()["intervals"] == {"m": None}


def test_adding_a_metric_does_not_change_the_others():
    alone = bootstrap_means({"m": MIXED}).intervals["m"]
    assert bootstrap_means({"n": [0.0] * 10, "m": MIXED}).intervals["m"] == alone


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"confidence": 1.0}, "confidence"),
        ({"confidence": 0.0}, "confidence"),
        ({"resamples": 0}, "resamples"),
    ],
)
def test_bad_settings_are_rejected(kwargs: dict[str, float], message: str):
    with pytest.raises(ValueError, match=message):
        bootstrap_means({"m": MIXED}, **kwargs)  # type: ignore[arg-type]


def test_metrics_with_different_sizes_are_rejected():
    with pytest.raises(ValueError, match="same number"):
        bootstrap_means({"m": [1.0, 0.0], "n": [1.0]})


def test_run_eval_counts_errors_as_zero_in_the_interval():
    class HalfBroken:
        name = "half"

        def generate(self, prompt: str) -> str:
            if int(prompt) % 2:
                raise RuntimeError("down")
            return prompt

    examples = [Example(str(n), str(n), (str(n),)) for n in range(20)]
    run = run_eval(examples, HalfBroken(), resolve_metrics(["exact_match"]))
    assert run.bootstrap is not None
    interval = run.bootstrap.intervals["exact_match"]
    assert interval == bootstrap_means({"m": [1.0, 0.0] * 10}).intervals["m"]
    assert interval is not None and interval.high < 1.0


def test_run_eval_on_no_examples_has_no_interval():
    run = run_eval([], EchoModel(), resolve_metrics(["exact_match"]))
    assert run.aggregate == {"exact_match": 0.0}
    assert run.to_dict()["confidence_intervals"]["intervals"] == {"exact_match": None}


def test_interval_text():
    assert str(Interval(0.125, 1.0)) == "[0.125, 1.000]"
