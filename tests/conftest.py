"""Shared test set-up: the hypothesis profiles, and stand-ins for other programs.

``ci`` is used when the ``CI`` environment variable is set, as it is on GitHub
Actions: the examples are derived from the test itself, not from a random
seed, so every run tries the same inputs and a failure can be repeated.
``dev`` is the local default and tries new inputs on every run.
Choose one by hand with ``HYPOTHESIS_PROFILE=ci pytest``.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

settings.register_profile(
    "ci",
    derandomize=True,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", deadline=None, max_examples=100)

settings.register_profile("hunt", deadline=None, max_examples=3000)
settings.load_profile(
    os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev")
)


# --- stand-ins for other programs and for the Messages API --------------------

_PROXY_VARIABLES = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
)


@pytest.fixture
def fake_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, str], Path]:
    """Install a fake executable, written in Python, on ``PATH`` under a given name.

    Returns a function ``(name, python_source) -> path``. On Windows the
    program is an ``.exe`` made the way pip makes one for an installed tool,
    elsewhere a script with a ``#!`` line; either way it is found by name.
    """
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    def install(name: str, source: str) -> Path:
        if os.name == "nt":
            scripts = pytest.importorskip("pip._vendor.distlib.scripts")
            source_dir = tmp_path / "fake-src"
            source_dir.mkdir(exist_ok=True)
            (source_dir / f"{name}.py").write_text(f"#!python\n{source}", encoding="utf-8")
            maker = scripts.ScriptMaker(str(source_dir), str(bin_dir), add_launchers=True)
            maker.executable = sys.executable
            maker.make(f"{name}.py")
            program = bin_dir / f"{name}.exe"
        else:
            script = bin_dir / f"{name}_fake.py"
            script.write_text(source, encoding="utf-8")
            program = bin_dir / name
            program.write_text(
                f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
            )
            program.chmod(program.stat().st_mode | stat.S_IXUSR)
        return program

    return install


@pytest.fixture
def local_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Settings for tests that talk to the local stub API through the real SDK."""
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("EVALBENCH_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("EVALBENCH_MODEL", raising=False)
    yield
