"""Bugs found when the round 3 changes were reviewed."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest

from evalbench import metrics, regex_worker
from evalbench.cli import main

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _restore_regex_timeout():
    before = metrics.get_regex_timeout()
    yield
    metrics.set_regex_timeout(before)


def test_the_readme_section_named_by_the_timeout_error_exists(monkeypatch: pytest.MonkeyPatch):
    def too_slow(*_args: object) -> bool:
        raise regex_worker.RegexTimeoutError("no result")

    monkeypatch.setattr(regex_worker, "search", too_slow)
    with pytest.raises(metrics.MetricError) as raised:
        metrics.regex_match("aaa", "a+")
    named = re.search(r"see '(.+?)' in the README", str(raised.value))
    assert named, str(raised.value)
    headings = [
        line.lstrip("# ").replace("`", "")
        for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    ]
    assert named[1] in headings


def test_the_worker_module_names_a_readme_section_that_exists():
    named = re.search(r'see "(.+?)" in the\s+README', regex_worker.__doc__ or "")
    assert named
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("`", "")
    assert f"### {named[1]}" in readme


def test_a_time_limit_the_platform_cannot_wait_for_is_refused():
    with pytest.raises(ValueError, match="regex timeout"):
        metrics.set_regex_timeout(threading.TIMEOUT_MAX * 2)
    with pytest.raises(ValueError, match="regex timeout"):
        metrics.set_regex_timeout(1e300)


def test_cli_refuses_a_huge_regex_timeout_before_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text('{"id": "a", "input": "x", "expected": "x+"}\n', encoding="utf-8")
    code = main([
        "run", "--dataset", str(dataset), "--model", "echo", "--metrics", "regex_match",
        "--regex-timeout", "1e300", "--out-dir", str(tmp_path / "out"),
    ])
    assert code == 2
    assert "--regex-timeout" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_markdown_backticks_do_not_glue_to_the_words_they_mark():
    """Found with the docuquery example: its answers quote commands in backticks."""
    answer = "Run `harbor release rollback` with the tag."
    assert metrics.contains(answer, "harbor release rollback") == 1.0
    assert metrics.exact_match("`Paris`", "Paris") == 1.0
    assert metrics.token_f1("`a` `b`", "a b") == 1.0
    assert metrics.normalize("``x``  `y`") == "x y"
    # A reference that is only a backtick is still compared, like other punctuation.
    assert metrics.exact_match("`", "`") == 1.0
    assert metrics.exact_match("x", "`") == 0.0


def test_no_message_tells_the_user_to_install_the_package_by_name_from_pypi():
    """The README says the name on PyPI is not this project; the hints must not send people there."""
    for path in sorted((ROOT / "src" / "evalbench").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert 'pip install "llm-eval-bench' not in text, path.name
        assert 'pip install -U "llm-eval-bench' not in text, path.name


def test_the_missing_sdk_hint_names_the_extra(monkeypatch: pytest.MonkeyPatch):
    import builtins

    from evalbench.models import ModelError, create_sdk_client

    real_import = builtins.__import__

    def no_anthropic(name: str, *args: object, **kwargs: object) -> object:
        if name == "anthropic":
            raise ImportError("No module named 'anthropic'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setattr(builtins, "__import__", no_anthropic)
    with pytest.raises(ModelError) as raised:
        create_sdk_client()
    assert "[anthropic]" in str(raised.value)
    assert "llm-eval-bench[" not in str(raised.value)
