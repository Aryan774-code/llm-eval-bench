"""Print the section of CHANGELOG.md for one version, for the release notes.

Usage::

    python scripts/changelog_section.py 0.3.0

Prints everything under the heading ``## 0.3.0 - <date>`` up to the next
version heading. Exits with code 1 if the changelog has no such section.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def section(text: str, version: str) -> str | None:
    """The body of the section for ``version``, or ``None`` if there is none."""
    match = re.search(
        rf"^## {re.escape(version)}(?: - [^\n]*)?\n(.*?)(?=^## |\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match[1].strip() + "\n" if match else None


def main(argv: list[str]) -> int:
    """Print the section named on the command line."""
    if len(argv) != 1:
        print("usage: changelog_section.py VERSION", file=sys.stderr)
        return 2
    body = section(CHANGELOG.read_text(encoding="utf-8"), argv[0])
    if body is None:
        print(f"CHANGELOG.md has no section for {argv[0]}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(body.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
