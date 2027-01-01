# Contributing

Thanks for looking. This is a small personal project; issues and small pull
requests are welcome.

## Set-up

Python 3.11 or newer.

```bash
git clone https://github.com/Aryan774-code/llm-eval-bench.git
cd llm-eval-bench
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

No request of the test suite leaves the machine and no API key is needed. The
tests of the Claude paths run the real `anthropic` SDK against a stub server on
127.0.0.1, and the tests of the `command` model run fake programs written in
Python.

## The checks

CI runs these on Python 3.11 to 3.14 on Linux and on Windows. Run them before
you push:

```bash
ruff check .
mypy src
pytest --cov
python -m build && twine check dist/*
python scripts/measure_quality.py
```

`HYPOTHESIS_PROFILE=ci pytest` runs the property-based tests with the same
fixed inputs as CI.

## The rules

- **Every fix needs a test, and the test must fail before the fix.** Write the
  test, run it against the unfixed code, see it fail for the right reason, then
  fix. A bug that hypothesis finds becomes an ordinary test with the failing
  input written out.
- **A change to scoring is a change to every user's numbers.** If the same
  output can score differently after your change, say so in the changelog under
  "Scores change in this release", with an example in each direction, and add
  the case to `tests/reference_cases.py`.
- **Do not tune the tool to the reference set quietly.** If a case in
  `tests/reference_cases.py` shows a bug and you fix it, the README's "Measured
  quality" section must give the number before and after.
- **No new runtime dependencies.** The package runs on the standard library.
  Development tools go in the `dev` extra.
- **Tests stay offline.** Use a stub model or a stub client; never call a live
  service.
- **Think about Windows.** Give `encoding=` on every `open`, do not rely on
  signals or on `\n` line endings in files you read, and close files before
  replacing them.
- **Document what users can see.** A new option goes into `docs/reference.md`
  (a test fails otherwise) and a user-visible change into `CHANGELOG.md`.
  Output quoted in the README and the tutorial is checked by a test, so run the
  command and paste what it prints.

## Out of scope

These have been decided against, to keep the tool small: a model-graded or
semantic metric, multi-turn or tool-use datasets, and languages without spaces
between words.

## Releases

The version lives in `src/evalbench/__init__.py`. A release is a tag `vX.Y.Z`
on `main` that equals that version; the release workflow runs the whole
test workflow on the tag, stops if anything fails, and then builds the wheel and
the source archive and attaches them to a GitHub Release with the matching
changelog section. If that release was already published by hand, the workflow
leaves it as it is and only adds the files it lacks. The project is not published
on PyPI.
