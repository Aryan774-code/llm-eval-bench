# Changelog

## Unreleased

### Added

- `evalbench compare OLD NEW [--json]` shows aggregate deltas and which examples
  improved, regressed, errored, were added or were removed between two
  `report.json` files. It reads reports written by 0.1.0.
- `evalbench run --fail-under METRIC=VALUE` (repeatable) exits with code 3 when a
  mean is below its threshold. Errored examples count as 0.
- Seeded bootstrap 95% confidence intervals in the summary, `report.md` and
  `report.json` (new key `confidence_intervals`), with `--seed`.

### Fixed

These change scores compared with 0.1.0:

- A reference made up only of articles or punctuation ("A", "%") scored 1 against
  an empty output or a different symbol, and `contains` never found it.
- "-5" scored 1 against "5" because the minus sign was removed as punctuation.
  "-5" with a hyphen and with a Unicode minus sign now compare equal.
- An empty reference matched an output made up only of articles or punctuation.
- Composed and decomposed forms of an accented letter did not match, and a
  decomposed "à" lost its letter as if it were the article "a".

Other fixes:

- A UTF-8 byte order mark in a dataset or rules file was rejected as invalid JSON.
- A dataset or rules file that is not UTF-8, or is a folder, ended in a traceback
  with exit code 1. It is now a clear error with exit code 2.
- An unusable `--out-dir` was only noticed after the whole run, losing the
  results. It is now checked before the model is called.
- A lone surrogate in an input or output crashed report writing after the run.
- `"id": null` became the id "None", so a second one was a duplicate. It now
  counts as a missing id.
- Text containing `\|` broke the row in the Markdown report.
