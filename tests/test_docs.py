"""The documentation is tested: its commands run, and its option lists are complete."""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
import shutil
from pathlib import Path

import pytest

from evalbench import __version__
from evalbench.cli import build_parser, main

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ["README.md", "docs/tutorial.md"]
REQUIRED = [
    "docs/tutorial.md", "docs/reference.md", "docs/troubleshooting.md", "docs/integration.md",
    "SECURITY.md", "CONTRIBUTING.md",
]
_VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")


def fenced_blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def console_commands(document: str) -> list[tuple[str, list[str]]]:
    """Every ``$ evalbench ...`` command of the document with the output shown under it."""
    text = (ROOT / document).read_text(encoding="utf-8")
    commands: list[tuple[str, list[str]]] = []
    for block in fenced_blocks(text, "console"):
        for line in block.splitlines():
            if line.startswith("$ "):
                commands.append((line[2:], []))
            elif commands:
                commands[-1][1].append(line)
    return commands


def matches(expected: list[str], actual: list[str]) -> bool:
    """Compare line by line. An expected line of "..." stands for any number of lines."""
    if not expected:
        return not actual
    if expected[0] == "...":
        return any(matches(expected[1:], actual[skip:]) for skip in range(len(actual) + 1))
    return bool(actual) and expected[0] == actual[0] and matches(expected[1:], actual[1:])


def run_command(command: str) -> str:
    arguments = shlex.split(command)
    assert arguments[0] == "evalbench", command
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        try:
            main(arguments[1:])
        except SystemExit:  # --version
            pass
    return output.getvalue()


@pytest.mark.parametrize("document", DOCUMENTS)
def test_the_commands_in_the_documentation_print_what_it_shows(
    document: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    commands = console_commands(document)
    assert commands, f"{document} has no console examples"
    for command, shown in commands:
        actual = _VERSION_RE.sub("X.Y.Z", run_command(command)).splitlines()
        expected = _VERSION_RE.sub("X.Y.Z", "\n".join(shown)).splitlines()
        assert matches(expected, actual), (
            f"{document}: the output of `{command}` is not what the document shows:\n"
            + "\n".join(actual)
        )


def test_the_python_example_in_the_readme_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    blocks = fenced_blocks((ROOT / "README.md").read_text(encoding="utf-8"), "python")
    assert blocks
    for block in blocks:
        exec(compile(block, "README.md", "exec"), {"__name__": "readme"})  # noqa: S102
    assert "'exact_match': 0.375" in capsys.readouterr().out
    assert (tmp_path / "reports" / "report.json").is_file()


def test_the_documents_show_the_current_version():
    tutorial = (ROOT / "docs" / "tutorial.md").read_text(encoding="utf-8")
    assert f"evalbench {__version__}" in tutorial
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"llm_eval_bench-{__version__}-py3-none-any.whl" in readme
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(__version__)} - \d{{4}}-\d\d-\d\d$", changelog, re.MULTILINE)


def test_the_readme_links_to_every_document_and_stays_short():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for document in REQUIRED:
        assert (ROOT / document).is_file(), document
        assert f"]({document})" in readme, document
    assert len(readme.splitlines()) <= 320


def test_links_between_the_documents_point_at_files_that_exist():
    for document in ["README.md", "CONTRIBUTING.md", "SECURITY.md", *sorted(
        str(path.relative_to(ROOT)) for path in (ROOT / "docs").glob("*.md")
    )]:
        text = (ROOT / document).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            if "://" in target:
                continue
            assert ((ROOT / document).parent / target).exists(), f"{document} links to {target}"


def subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise AssertionError("the parser has no subcommands")


def section(text: str, heading: str) -> str:
    """The part of a Markdown text under ``heading``, up to the next heading of its level."""
    level = heading.split(" ", 1)[0]
    match = re.search(
        rf"^{re.escape(heading)}\n(.*?)(?=^{level} |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert match, f"the document has no section '{heading}'"
    return match[1]


def test_every_command_and_option_is_in_the_reference():
    """Fails when an option is added to the command line but not to docs/reference.md."""
    reference = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    parser = build_parser()
    missing: list[str] = []
    for option in ("--version", "--help"):
        if f"`{option}`" not in reference:
            missing.append(option)
    for name, command in subcommands(parser).items():
        part = section(reference, f"## `evalbench {name}`")
        for action in command._actions:
            flags = [flag for flag in action.option_strings if flag.startswith("--")]
            wanted = flags if flags else [action.dest.upper()]
            if isinstance(action, argparse._HelpAction):
                continue
            for flag in wanted:
                if not re.search(rf"`{re.escape(flag)}[ `]", part):
                    missing.append(f"{name}: {flag}")
    assert missing == []


def test_every_exit_code_metric_and_setting_is_in_the_reference():
    from evalbench import cli, metrics, models

    reference = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    codes = section(reference, "## Exit codes")
    for name in dir(cli):
        if name.startswith("EXIT_"):
            assert f"| `{getattr(cli, name)}` |" in codes, name
    for metric in metrics.METRICS:
        assert f"`{metric}`" in reference
    from evalbench import judge

    for variable in (
        models.MODEL_ENV_VAR, models.API_KEY_ENV_VAR, models.BASE_URL_ENV_VAR,
        judge.JUDGE_MODEL_ENV_VAR, "HYPOTHESIS_PROFILE",
    ):
        assert f"`{variable}`" in reference
    assert f"`{models.DEFAULT_MODEL}`" in reference
    assert f"`{judge.DEFAULT_JUDGE_MODEL}`" in reference
    assert f"`{judge.DEFAULT_CACHE_DIR.as_posix()}`" in reference
    for key in models._COMMAND_KEYS:
        assert f"| `{key}` |" in section(reference, "### The `command` model")


def test_the_readme_has_a_stability_section_and_says_what_was_only_run_against_stubs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    stability = section(readme, "## Stability")
    assert "0.x" in stability and f"{__version__.rsplit('.', 1)[0]}.x" in stability
    assert "docs/integration.md" in stability
    flat = " ".join(readme.split())
    assert "only been run against a stub judge" in flat
    assert "No test calls a live service" in flat
    reference = " ".join((ROOT / "docs" / "reference.md").read_text(encoding="utf-8").split())
    assert "only ever been run against a stub judge" in reference


# --- release notes and workflows ------------------------------------------------


def load_changelog_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "changelog_section", ROOT / "scripts" / "changelog_section.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_release_notes_are_the_changelog_section_of_the_version(
    capsysbinary: pytest.CaptureFixture[bytes],
):
    script = load_changelog_script()
    assert script.main([__version__]) == 0
    notes = capsysbinary.readouterr().out.decode("utf-8")
    assert notes.startswith("### ")
    assert "\n## " not in notes  # it stops before the next version
    assert "0.1.0" not in notes
    assert script.main(["9.9.9"]) == 1
    assert script.main([]) == 2


def test_changelog_sections_are_cut_at_the_next_version():
    script = load_changelog_script()
    text = "# Changelog\n\n## 0.2.0 - 2026-01-02\n\nSecond.\n\n### Added\n\n- x\n\n## 0.1.0\n\nFirst.\n"
    assert script.section(text, "0.2.0") == "Second.\n\n### Added\n\n- x\n"
    assert script.section(text, "0.1.0") == "First.\n"
    assert script.section(text, "0.2") is None
    assert script.section(text.replace("\n", "\r\n"), "0.3.0") is None


def test_the_release_workflow_checks_the_tag_and_only_it_may_write():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'tags: ["v*"]' in release
    assert '"v$version" != "$GITHUB_REF_NAME"' in release
    assert "python -m build" in release and "twine check dist/*" in release
    assert "gh release create" in release and "--notes-file" in release
    assert release.count("contents: write") == 1
    assert "pypi" not in release.lower().replace("nothing is uploaded to pypi", "")
    tests = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "contents: write" not in tests
    assert "pytest-github-actions-annotate-failures" in tests


def test_a_release_waits_for_the_tests():
    workflows = ROOT / ".github" / "workflows"
    release = (workflows / "release.yml").read_text(encoding="utf-8")
    tests = (workflows / "tests.yml").read_text(encoding="utf-8")
    assert "  workflow_call:" in tests
    assert "  tests:\n    uses: ./.github/workflows/tests.yml\n" in release
    assert "  release:\n    needs: tests " in release
