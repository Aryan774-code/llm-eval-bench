# Changelog

## 0.6.2 - 2027-01-02

### Scores change in this release

To put an old report on the new rules, run `evalbench rescore`.

- **"A" as an answer is a label in front of more words.** "The options are C and B"
  contained "A and B", and "B is correct" contained "A is correct", because the "A" was
  taken for an article. Both score 0 now. In the other direction, "A is correct" and
  "Answer: A because ..." contain "A", as the same texts with "B" always did. "A cat" and "A
  dog barks" still lose the article.
- **A number next to a symbol is found.** "100°C", "x=5", "2+2=4", "~42", "|42|" and "$x = 42$"
  did not contain the number. "$42$" and "<b>42</b>" equal "42" now, "100°C" equals
  "100 °C", and "x=5" equals "x = 5". "$5", ">5", "<5", "±5" and "5+" still differ from "5".
- **Symbols that change an answer are kept.** "50" equalled "50%", "3-4" equalled "3/4", "C#"
  equalled "C" and "x != 5" equalled "x = 5"; all score 0 now. `contains` no longer finds
  "50%" in "50 euros", but still finds "50" in "50%". In the other direction, "50 percent"
  equals "50%". If your references leave out the percent sign and the answers have it,
  `exact_match` drops: list both as references, or use `contains`. "24/7" and "9/11" no
  longer equal "24-7" and "9-11".
- **An exponent is also read behind "]", "}", "|" and emphasis.** "[a+b]²" equalled "[a+b]2"
  and equals "[a+b]^2" now. So do "*x*²" and "x^2", and "x^{2}" and "x^2".

### Changes you may notice

- A question that is too long for the command line of a `command` model is an error that
  says so and names `"input": "stdin"`. Before, it said `could not be started
  (FileNotFoundError)` on Windows.
- `evalbench run --resume --judge-dry-run` looks at the saved answers and leaves out
  those whose verdict is cached. Before, it counted every example. Like the run itself, it
  stops with exit code 2 if the saved results were made with other settings.
- In a calibration set, `"id": null` means no id, as it does in a dataset. Before, such
  an item was called "None".

## 0.6.1 - 2027-01-02

### Scores change in this release

To put an old report on the new rules, run `evalbench rescore`.

- **The sign of an amount is kept with letters or a space.** "-US$5", "-R$5",
  "-€ 500", "-$ 5" and "-USD 5" equalled the positive amount and score 0 against it
  now. In the other direction, "US$-5" equals "-US$5", and "€ -500" equals "-€ 500".
  "US$3-US$5" is still a range, and "- $5" and "sub-US$5" are not negative.
- **A raised number is an exponent.** "10²" equalled "102" and "x²" equalled "x2";
  both score 0 now. In the other direction, "10²" equals "10^2", "10⁻³" equals
  "10^-3" and "9.8 m/s²" equals "9.8 m/s^2". Square and cubic units may still be
  typed "m2" and "km3". "½", "CO₂" and "Ca²⁺" are read as before. A raised footnote mark
  is read as an exponent: "50¹" no longer equals "501".

### Security

- **On Windows, a question could run a command.** If the program of a `command`
  model was a `.cmd` or `.bat` file and got the question as an argument, `cmd.exe`
  ran the part of a question after an `&`. This combination is refused now with exit
  code 2, before anything is started. Set `"input": "stdin"`, or start the `.exe` or
  `python -m` instead. Batch files that read standard input work as before.

### Changes you may notice

- `timeout_seconds` of a `command` model ends the program together with the
  processes it started. Before, they lived on, and on Windows the run waited for
  them: a limit of 1 second could take as long as the program wanted.
- Ctrl-C ends the programs of a `command` model that are running. Their examples are
  saved as errors, and `--resume` runs them again. Requests to Claude in flight
  still finish and are saved.
- `evalbench rescore` with `regex_match` checks every pattern first, as `run` does. An
  invalid or refused pattern is exit code 2 and nothing is written. Before, it wrote
  a report with errors in it and returned 1.

## 0.6.0 - 2027-01-01

### Scores change in this release

To put an old report on the new rules, run `evalbench rescore`.

- **A capital "A" at the end of a line is a label, not an article.** An output
  such as "Answer: A" with an explanation on the next line lost its "A", so
  `contains` scored 0 against "A", while "B", "C" and "D" scored 1. In the other
  direction, "A" above "It rained." no longer equals "It rained.". "A dog barks"
  and "Note: A dog barks" still lose the article.
- **A contraction is one word.** "I'd pick B" contained the answer "D" and "I
  don't know" contained "T"; both score 0 now. `contains` no longer finds the "I"
  in "I'd" either. In the other direction, "don't" typed with a straight or a
  curly apostrophe still equals the other. "Paris's" still contains "Paris".
- **A comma after a grouped number ends the number.** "12,500, of whom 300 left"
  did not contain "12500" and scores 1 now. In the other direction, "about 1,000,
  or so" contained "1" and scores 0 now.
- **The sign of an amount is kept.** "-$5" equalled "$5" and scores 0 now. In the
  other direction, "$-5" equals "-$5". "$3-$5" is still a range.

### Changes you may notice

- Requests that were paid for but gave no output now count in the token usage: a
  refusal of the model, and a judge reply that was refused, cut off or empty. The
  totals in the reports were too low. These examples are still errors. In
  `report.json`, `usage` of a refused example holds its tokens; it was null.

### Fixed

- The release workflow no longer fails at its last step when the release was
  already published by hand. It leaves that release as it is and only adds the
  files it lacks.

## 0.5.0 - 2027-01-01

### Scores change in this release

To put an old report on the new rules, run `evalbench rescore`.

- **An article next to Markdown emphasis is removed like any other.** The output
  "**The Eiffel Tower**" scored 0 in `exact_match` against "Eiffel Tower",
  although "The Eiffel Tower" scored 1. A letter emphasised on its own stays, so
  "**A** is correct" still contains the answer "A".
- **"state-of-the-art" equals "state of the art".** The article between the
  hyphens was kept and the one between the spaces removed. Letters and numbers on
  their own, as in "3-a-2", are not touched.
- An "A" that starts a text after a blank is an article, as without the blank.
- **A metric that fails no longer takes the other scores with it.** When
  `regex_match` ran out of time or the judge gave no verdict, the example counted
  as 0 for every metric. It now counts as 0 for the metric that failed. The
  example still has an `error`, and the exit code is still 1.

### Changes you may notice

- In `report.json`, `scores` of an example with an `error` can hold the metrics
  that worked. It used to be empty. If the model failed it still is. If several
  metrics fail, `error` names them all, separated by `; `.
- The judge is asked about an answer even when an earlier metric failed on it.

### Fixed

- Normalising a long text with many capital "A"s no longer takes time that grows
  with the square of its length.

## 0.4.0 - 2026-12-29

### Scores change in this release

- The backtick is treated as punctuation by `exact_match`, `contains`,
  `token_f1` and `rouge_l`. An output such as "Run `make test` first" used to
  be tokenised with the backticks stuck to the words, so `contains` did not
  find "make test" in it. Scores of outputs with Markdown code can go up;
  nothing else changes. `regex_match` runs on the raw output and is not
  affected. To put an old report on the new rule, run `evalbench rescore`.

### Added

- **`--json` on `run`, `rescore`, `metrics` and `calibrate`** prints one JSON
  object on stdout and nothing else there; messages stay on stderr. Every
  object, `report.json` and `compare --json` included, now carries
  `"schema_version": 1`. The shapes, with captured examples, are in the new
  [docs/integration.md](docs/integration.md), and tests compare real output
  with that page.
- **`from evalbench import evaluate`**: one documented function that runs a
  dataset through a model and returns the run.
- **`command` model.** `--model command:<file.json>` starts a configured
  program once per example, without a shell, with the question as an argument
  or on standard input, a timeout, and an optional `json_path` that picks the
  answer out of JSON output. A failing or slow program is an example error.
  Two example configurations with datasets are in `examples/command/`, for
  `docuquery ask --json` and for `mini-agent`.
- **`llm_judge` metric, optional and off by default.** Claude grades each
  answer from 1 to 5 against the references and a rubric. The prompt and the
  rubric are versioned and written into the report with the judge model;
  verdicts are cached on disk by a hash of prompt, rubric, model, question,
  answer and references; a malformed verdict is retried once and then
  recorded as an example error; `--judge-budget` caps the requests and
  `--judge-dry-run` counts them without sending any; the reports say that
  judged scores are not repeatable. New options: `--judge-model`,
  `--judge-rubric`, `--judge-cache`, `--judge-budget`, `--judge-dry-run`, and
  the `EVALBENCH_JUDGE_MODEL` variable.
- **`evalbench calibrate`** runs the judge over 40 hand-scored answers that
  ship with the package, or a set of your own, and reports exact agreement,
  agreement within one point, mean absolute error and weighted kappa. It has
  only been run against a stub judge.
- **`--base-url` and `ANTHROPIC_BASE_URL`** set the address the anthropic model
  and the judge send to, for example a local gateway. The key goes to that
  address only.
- A "Stability" section in the README.

### Fixed

- `--regex-timeout` accepted values too large to wait for, such as `1e300`.
  The run then started and every example errored with `OverflowError`. Values
  above 86400 are now refused with exit code 2 before the run.
- The error of a `regex_match` search that ran out of time pointed to a README
  section that does not exist. It now names the real one.
- The hint shown when the `anthropic` package is missing said
  `pip install "llm-eval-bench[anthropic]"`, a name on PyPI that is not this
  project. It now names the extra and the install from a clone.

### Changed

- `report.json` has two new keys, `schema_version` and `judge` (null unless
  `llm_judge` ran). Each result, in `report.json` and in `results.jsonl`, has
  a new `judge` key. `compare --json` has `schema_version` and `command`.
  Nothing was removed.
- The header of `results.jsonl` has a `command` key. Files written by 0.3.0
  can still be resumed.
- `evalbench metrics` lists `llm_judge` as a sixth name.
- The `dev` extra installs the `anthropic` SDK, because the tests now run the
  real SDK against a stub server on 127.0.0.1. The package itself still has no
  required dependency, and without the `anthropic` extra nothing new is
  imported.

## 0.3.0 - 2026-12-29

### Scores change in this release

Three normalisation bugs are fixed, so the same outputs can score differently
than under 0.2.0. They were found by a table of hand-judged answer pairs (see
"Measured quality" in the README). To put an old report on the new rules, run
`evalbench rescore old/report.json` and compare the result.

Scores that go down (wrong answers that used to get credit):

- The decimal point of a number is kept, so "3.14" is one token. "3.14" no
  longer equals "3 14", it no longer earns half marks on `token_f1` against
  "3.15", and `contains` no longer finds "3" or "14" in it.
- ".5" no longer equals "5". A point that starts a number is read as "0.", so
  ".5" equals "0.5".

Scores that go up (right answers that used to be missed):

- A fraction typed as one character equals the typed-out one: "½" matches
  "1/2", and "1½" is read as "1 1/2".

A number with two points, such as the date "12.05.2024", is split at its points
as before. `regex_match` runs on the raw output and its scores do not change.

### Added

- `regex_match` has a real time limit. Every search runs in a helper process
  and is stopped after `--regex-timeout SECONDS` (default 2, on `run` and
  `rescore`). The example is recorded with the error `MetricError: regex_match
  gave up after 2 s ...`, counts as 0, and the run goes on. This catches the
  patterns that the check before the run misses, such as `(a|aa)+$`, and works
  the same on Linux, macOS and Windows. `--regex-timeout 0` switches the limit
  off and matches in-process. The limit costs about 24 microseconds per search
  on a short output where an in-process search takes 0.3; the README has the
  measured numbers.
- From Python: `evalbench.metrics.set_regex_timeout` and `get_regex_timeout`,
  and the module `evalbench.regex_worker`.
- `examples/regex_sample.jsonl`, a small dataset whose references are patterns.
- Documentation: `docs/tutorial.md`, `docs/reference.md`,
  `docs/troubleshooting.md`, `SECURITY.md` and `CONTRIBUTING.md`. The README is
  shorter and links to them.
- Each version is published on the GitHub Releases page with a wheel and a
  source archive, built by a workflow when a version tag is pushed.
- `scripts/measure_quality.py` scores 25 hand-worked `token_f1` cases, 25
  hand-worked `rouge_l` cases and 77 answer pairs for `exact_match`. The data
  is synthetic and was written alongside the tool.
- Property-based tests (hypothesis, in the `dev` extra), a test that runs the
  commands shown in the README and the tutorial, and a test that fails when a
  command line option is missing from the reference.

### Fixed

- `--resume` together with `--limit`, or with a dataset that had lost some
  lines, rewrote `results.jsonl` with only the examples of the current run. The
  other saved outputs were gone, and the next full `--resume` paid for them
  again. Saved results that a run does not look at now stay in the file.
- `--resume` sent an example to the model again when only its scoring had
  failed, although its output was saved. The saved output is now scored again
  and the model is not called. Examples whose model call failed are still sent
  again.
- A pattern with conflicting inline flags, such as `(?a)(?u)x`, ended in a
  traceback. It is now refused like any other invalid pattern, with exit code 2.
- A line break in a model name, dataset path or `--group-by` key broke the
  details list or a heading of `report.md`. It is now written as a space.

### Changed

- The README told readers that `regex_match` has no time limit; it has one now.
  The pattern check before the run is unchanged.
- CI: failing tests are shown on the run's summary page, the type check
  installs the optional `anthropic` extra, the coverage floor applies on Linux
  only, and the checkout and setup-python actions are at their current major
  versions.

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
