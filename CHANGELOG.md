# Changelog

## 0.2.0 - 2026-12-29

### Scores change in this release

Several fixes below change how text is normalised, so the same outputs can score
differently than under 0.1.0. Most changes turn a false match into a miss or a
false miss into a match. Reports now record the version that wrote them, and
`evalbench compare` warns when two reports come from different versions. To put
an old report on the new rules, run `evalbench rescore old/report.json` and
compare the result.

Scores that go down (wrong answers that used to get full marks):

- A letter that only looks like an article is no longer removed. "Vitamin" no
  longer matches "Vitamin A", "Plan" no longer matches "Plan A", "U.S." no
  longer matches "U.S.A.", and "A B" no longer matches "B". Articles are now
  removed only in front of another word, and a capital "A" in the middle of a
  sentence is kept. "The Paris" still matches "Paris".
- "–5" and "—5" (en dash, em dash) no longer match "5". Any dash directly before
  a number is a minus sign, so they now match "-5".

Fixed after 0.1.0 and first released here, in both directions:

- A reference made up only of articles or punctuation ("A", "%") scored 1 against
  an empty output or a different symbol, and `contains` never found it.
- "-5" scored 1 against "5" because the minus sign was removed as punctuation.
  "-5" with a hyphen and with a Unicode minus sign now compare equal.
- An empty reference matched an output made up only of articles or punctuation.
- Composed and decomposed forms of an accented letter did not match, and a
  decomposed "à" lost its letter as if it were the article "a".

Scores that go up (right answers that used to be missed):

- "1,000" matches "1000": the commas of a grouped number are removed.
- Fullwidth and other compatibility forms match their plain form ("４２" and
  "42"), through Unicode NFKC.
- Text with a zero-width space, a byte order mark or another invisible character
  matches the text without it.
- Case is folded with `casefold`, so "STRASSE" matches "straße".

`token_f1`, `rouge_l` and `contains` use the same normalisation and change in
the same way. `regex_match` runs on the raw output and is not affected, except
that some patterns are now refused (see below).

### Added

- `evalbench run --resume` continues an interrupted run. Every finished example
  is appended to `results.jsonl` in `--out-dir` as it completes. `--resume`
  reuses the saved outputs, scores them again, retries the examples that
  errored, and only calls the model for what is missing. Ctrl-C now stops the
  run cleanly with exit code 130 and says how many results were saved.
- Progress lines on stderr, one per finished example. On by default on a
  terminal; `--progress` and `--no-progress` force them.
- `evalbench run --group-by KEY` reports the mean of every metric for each value
  of a dataset field, in the summary, `report.md` and `report.json` (`groups`).
  The sample dataset has a `topic` field to try it with.
- `evalbench rescore report.json [--metrics ...]` scores the outputs stored in a
  report again without calling a model, and writes a new report beside it.
- `evalbench run --max-tokens N` for the anthropic model. A reply that is cut
  off at the limit is marked `"truncated": true` in `report.json`, counted in
  both reports and warned about on stderr. It is still scored.
- `report.json` has new keys: `evalbench_version`, `usage` (requests and tokens,
  or null), `truncated`, `resumed`, `rescored_from`, `group_by` and `groups`,
  and per example `truncated`, `stop_reason`, `usage` and `metadata`. Reports
  from 0.1.0 can still be read by `compare` and `rescore`.
- `evalbench compare` shows the version of each report and warns when they differ.
- `python -m evalbench` runs the command line.
- A `py.typed` marker, so type checkers use the package's annotations.
- From Python: `run_eval` takes `on_complete`, `group_by` and `completed`;
  models may offer `generate_detailed` returning a `Generation`.
- `evalbench compare OLD NEW [--json]` shows aggregate deltas and which examples
  improved, regressed, errored, were added or were removed between two
  `report.json` files. It reads reports written by 0.1.0.
- `evalbench run --fail-under METRIC=VALUE` (repeatable) exits with code 3 when a
  mean is below its threshold. Errored examples count as 0.
- Seeded bootstrap 95% confidence intervals in the summary, `report.md` and
  `report.json` (new key `confidence_intervals`), with `--seed`.

### Fixed

- With `--metrics regex_match`, a pattern that does not compile was only found
  in the middle of the run, one errored example at a time. Every pattern is now
  checked before the first model call. A bad one exits with code 2 and names the
  file and line. This changes behaviour: such a dataset used to run and exit
  with code 1.
- `regex_match` had no guard against patterns that take exponential time:
  `(a+)+$` took more than five seconds on a 27-character output. A repeat that
  wraps another repeat with nothing required between the rounds is now refused,
  and so is a pattern over 1000 characters. The guard is a heuristic; the README
  says what it misses.
- An output folder that cannot be written to (read-only, or with a folder named
  `report.json` in it) was noticed only after the run, and the results were
  lost. It is now checked before the model is called, and exits with code 2.
- A failure while writing the reports ended in a traceback. It is now an error
  message with exit code 2, and the results are still in `results.jsonl`.
- A dataset line of 100,000 `[` characters, and a report whose score is an
  integer too large for a float (a 1 followed by 400 zeros), ended in a traceback. Both are now clear errors
  with exit code 2.
- A UTF-8 byte order mark in a dataset or rules file was rejected as invalid JSON.
- A dataset or rules file that is not UTF-8, or is a folder, ended in a traceback
  with exit code 1. It is now a clear error with exit code 2.
- An unusable `--out-dir` was only noticed after the whole run, losing the
  results. It is now checked before the model is called.
- A lone surrogate in an input or output crashed report writing after the run.
- `"id": null` became the id "None", so a second one was a duplicate. It now
  counts as a missing id.
- Text containing `\|` broke the row in the Markdown report.

### Changed

- The report files are written to a temporary name and moved into place, so a
  failed write leaves an earlier report intact.
- The version is defined once, in `evalbench/__init__.py`. Packaging uses the
  SPDX licence field and ships the licence file in the wheel.
- CI runs on Python 3.11 to 3.14 on Linux and on Windows, with ruff, mypy, a
  coverage floor and a package build.

## 0.1.0

First version: JSONL datasets, the five metrics, the echo, rule and anthropic
models, the concurrent runner, and the Markdown and JSON reports.
