# Reference

Everything the command line accepts, the files it reads and writes, and the
rules behind the scores. For a guided start see the [tutorial](tutorial.md).

- [Commands](#commands): [`run`](#evalbench-run), [`rescore`](#evalbench-rescore),
  [`compare`](#evalbench-compare), [`metrics`](#evalbench-metrics)
- [Exit codes](#exit-codes)
- [Settings](#settings)
- [Dataset format](#dataset-format)
- [Models](#models)
- [Metrics](#metrics) and [how text is normalised](#how-text-is-normalised)
- [`regex_match`: the pattern check and the time limit](#regex_match-the-pattern-check-and-the-time-limit)
- [Confidence intervals](#confidence-intervals)
- [Files that are written](#files-that-are-written)
- [Resuming](#resuming)
- [Using it from Python](#using-it-from-python)

## Commands

`evalbench` and `python -m evalbench` are the same command.

| Option | Meaning |
| --- | --- |
| `--version` | Print the version and exit. |
| `--help` | Print the commands, or with a command (`evalbench run --help`) its options. |

## `evalbench run`

Runs a model over a dataset, scores every output and writes the reports.

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset PATH` | required | The JSONL dataset. See [Dataset format](#dataset-format). |
| `--model SPEC` | required | `echo`, `rule:<rules.json>`, `anthropic` or `anthropic:<model id>`. See [Models](#models). |
| `--metrics LIST` | `exact_match,token_f1` | Comma-separated metric names. |
| `--concurrency N` | `4` | Number of worker threads, so of model calls in flight at once. |
| `--limit N` | all | Only evaluate the first N examples. |
| `--out-dir DIR` | `reports` | Where `report.json`, `report.md` and `results.jsonl` are written. |
| `--system TEXT` | none | System prompt. Used by the anthropic model only; the others ignore it. |
| `--max-tokens N` | `4096` | Longest reply to ask for, in tokens. Used by the anthropic model only. A reply cut off at this limit is marked as truncated. |
| `--resume` | off | Reuse the outputs saved in `results.jsonl` in `--out-dir` and only call the model for what is missing. See [Resuming](#resuming). |
| `--progress` | on a terminal | Print one line per finished example on stderr. |
| `--no-progress` | | Do not print those lines, even on a terminal. |
| `--group-by KEY` | none | Also report mean scores per value of this dataset field. |
| `--fail-under METRIC=VALUE` | none | Exit with code 3 if the mean of METRIC is below VALUE (0 to 1). Repeatable. |
| `--seed N` | `0` | Seed of the bootstrap confidence intervals. It is not passed to the model. |
| `--regex-timeout SECONDS` | `2` | Stop one `regex_match` search after this long and record the example as an error. `0` switches the limit off. |

What happens, in order:

1. The arguments, the dataset, every `regex_match` pattern, the thresholds and
   the output folder are checked. Anything wrong stops the command with exit
   code 2 before a model is called.
2. Each example's `input` is sent to the model, `--concurrency` at a time.
   Every finished example is appended to `results.jsonl` and flushed.
3. Each output is scored against the example's references.
4. `report.json` and `report.md` are written, the summary is printed to stdout,
   and warnings, progress and token usage to stderr.

`--group-by`: examples without the field are grouped as `(missing)`. A value
that is not a string is shown in its JSON form (`3`, `true`). Groups get no
confidence interval. `id`, `input` and `expected` are not fields you can group by.

`--fail-under`: a mean equal to the threshold passes. The metric must be one
that the run computes. Errored examples count as 0. The reports are written
whether or not a threshold is missed.

## `evalbench rescore`

Scores the outputs stored in a `report.json` again, without calling a model.

| Argument or option | Default | Meaning |
| --- | --- | --- |
| `REPORT` | required | The `report.json` to score again. |
| `--metrics LIST` | the report's metrics | Comma-separated metric names. |
| `--out-dir DIR` | `rescored` beside the report | Where the new `report.json` and `report.md` go. It may not be the folder of the original, which is never overwritten. |
| `--group-by KEY` | none | As in `run`. Needs a report written by 0.2.0 or later, because earlier reports did not store the dataset's extra fields. |
| `--fail-under METRIC=VALUE` | none | As in `run`. |
| `--seed N` | `0` | As in `run`. |
| `--regex-timeout SECONDS` | `2` | As in `run`. |

Examples whose model call failed have no output and stay errors. Examples
whose scoring failed, for example at the regex time limit, are scored again.
The new report keeps the model, dataset, start time and duration of the
original and records the version that wrote it in `rescored_from`.

## `evalbench compare`

Shows what changed between two `report.json` files.

| Argument or option | Meaning |
| --- | --- |
| `OLD` | The earlier `report.json`. |
| `NEW` | The later `report.json`. |
| `--json` | Print JSON instead of Markdown text. |

- Examples are matched by `id`. If an id is in both reports but its input or
  references differ, it is listed separately and not scored as a change.
- Deltas cover only the examples that are the same in both reports. When the
  sets differ, each report's mean over its own examples is also shown, without
  a delta.
- Only metrics present in both reports are compared. The others are named.
- An example that errored in either run is listed under errors, not as improved
  or regressed. It still counts as 0 in the means.
- An example is improved if a score rose and none fell, regressed in the
  reverse case, and mixed if both happened.
- When the reports were written by different versions, a note says so: scoring
  rules changed in 0.2.0 and in 0.3.0 (see the [changelog](../CHANGELOG.md)).
  Run `rescore` on the older report first to score both the same way.
- Reports written by 0.1.0 can be read.

The exit code is 0 whether or not anything changed, and 2 if a file is not a
usable report.

## `evalbench metrics`

Prints the metric names, one per line. It has no options.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean run, all thresholds met. For `compare`: the comparison was printed. |
| `1` | At least one example errored, in the model or in a metric. Any thresholds were still met. |
| `2` | Bad arguments, an unreadable or invalid input file, a refused regex pattern, or an unusable `--out-dir`. Nothing was sent to a model. |
| `3` | A `--fail-under` threshold was missed, whether or not examples errored. |
| `130` | The run was interrupted with Ctrl-C. The finished results are in `results.jsonl`. |

## Settings

There is no configuration file. Besides the options above:

| Environment variable | Used by | Meaning |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | `--model anthropic` | The API key. If it is missing the command stops before any request. |
| `EVALBENCH_MODEL` | `--model anthropic` | The model id when the option gives none. Default `claude-sonnet-5-6`. `--model anthropic:<model id>` overrides it. |
| `HYPOTHESIS_PROFILE` | the test suite only | `ci` (repeatable inputs, the default when `CI` is set) or `dev`. |

## Dataset format

A UTF-8 text file with one JSON object per line. Blank lines and a leading
byte order mark are ignored; Windows line endings are fine.

```json
{"id": "capital-france", "input": "What is the capital of France?", "expected": "Paris", "topic": "geography"}
{"id": "boiling-point", "input": "At what temperature in Celsius does water boil at sea level?", "expected": ["100", "100 degrees Celsius"], "topic": "science"}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `input` | yes | The prompt, a string. |
| `expected` | yes | A string, or a non-empty list of acceptable strings. With a list, each metric takes the best score over them. |
| `id` | no | Defaults to the line number. Set it if you compare or resume runs: line numbers shift when a line is inserted. Ids must be unique. |
| anything else | no | Kept as metadata: copied into `report.json` and usable with `--group-by`. |

Errors name the file and the line.

## Models

| `--model` value | Behaviour |
| --- | --- |
| `echo` | Returns the input unchanged. |
| `rule:<rules.json>` | Returns the response of the first rule whose pattern matches the input, or the default. |
| `anthropic` | One Messages API request per example, with the model from `EVALBENCH_MODEL` or the default. |
| `anthropic:<model id>` | The same, with this model. |

A rules file:

```json
{"default": "I don't know.",
 "rules": [{"pattern": "capital of France", "response": "Paris"}]}
```

Patterns are case-insensitive regular expressions searched anywhere in the
input. A response is a `re` template, so `\1` inserts a group and a literal
backslash is written `\\`.

The anthropic model needs `pip install -e ".[anthropic]"`. Every example is one
billed request. Requests and token usage are printed to stderr at the end and
stored in `report.json`, per example and in total. A reply that stops at
`--max-tokens` is still scored, but marked `"truncated": true`, counted in both
reports and warned about. A refusal is recorded as an error of that example.
There is no retry and no rate limiting.

## Metrics

All metrics return a value between 0 and 1.

| Name | Meaning |
| --- | --- |
| `exact_match` | 1 if the normalised output equals the normalised reference. |
| `contains` | 1 if the reference appears in the output as a run of whole tokens: "cat" is not found in "concatenate". An empty reference never matches. |
| `regex_match` | 1 if `expected`, read as a regular expression, matches somewhere in the raw output. Case is ignored and `.` matches a line break. Use `^` and `$` to require a full match. |
| `token_f1` | Harmonic mean of token precision and recall. Order is ignored; repeated tokens are counted as a multiset. Two empty texts score 1. |
| `rouge_l` | F1 over the longest common subsequence of tokens, so order matters. Precision and recall are weighted equally. Never above `token_f1`. |

An example that errored counts as 0 for every metric and stays in the
denominator of the mean.

### How text is normalised

`exact_match`, `contains`, `token_f1` and `rouge_l` compare normalised text:

- Unicode compatibility forms are unified (NFKC) and case is folded, so
  fullwidth "４２" equals "42", "STRASSE" equals "straße", and composed and
  decomposed accents compare equal.
- Invisible characters are removed: zero-width space, joiner and non-joiner,
  direction marks, word joiner, byte order mark and soft hyphen.
- The commas of a grouped number are removed, so "1,000" equals "1000". Only
  groups of exactly three digits count; "1,2" stays two numbers.
- A fraction typed as one character equals the typed-out one: "½" and "1/2".
- Punctuation is replaced by a space and whitespace is collapsed.
- The articles "a", "an" and "the" are removed where they are used as articles,
  that is, in front of another word: "The Paris" equals "Paris".

Four rules stop wrong answers from comparing equal:

- The minus sign of a negative number is kept, so "-5" does not match "5". A
  hyphen, an en dash, an em dash and the Unicode minus sign all count, so "–5"
  equals "-5".
- The decimal point of a number is kept, so "3.14" is one token: it does not
  equal "3 14", it earns nothing against "3.15", and `contains` does not find
  "3" in it. ".5" is read as "0.5". A number with two points ("12.05.2024") is
  not a decimal number and is split.
- A letter that only looks like an article is kept. That covers an "a" at the
  end ("Vitamin A", "Plan A"), inside an abbreviation ("U.S.A." is not "U.S."),
  before a single letter ("A B" is not "B"), and a capital "A" in the middle of
  a sentence ("Plan A is best").
- A reference that consists only of articles or punctuation, such as the
  operator "%", is compared with them kept. Otherwise nothing of it would be
  left and an empty output would match.

Two properties you might expect hold only with an exception, and the tests pin
both. Normalising a text twice gives the same result as once, unless a letter
was kept as a label: "U.S.A. today" becomes "u s a today", and that text on its
own would lose its "a". Scoring never normalises twice. And `token_f1` and
`rouge_l` give the same score whichever text is called the reference, unless
one of the two is punctuation only: the reference then decides how both are
tokenised.

## `regex_match`: the pattern check and the time limit

Python's regex engine backtracks, so some patterns take time that grows
exponentially with the output.

**The check before the run.** With `--metrics regex_match`, every pattern in
the dataset is compiled and checked before the first model call. The run stops
with exit code 2, naming the file and line, if a pattern:

- is not a valid regular expression;
- is longer than 1000 characters;
- has a repeat (`*`, `+`, `{n,}`, or `{n,m}` with m above 10) that wraps another
  such repeat with nothing required between the rounds. `(a+)+`, `(\w+\s?)*`
  and `(a+|b)+` are refused. `(\d+,)*\d+` is fine, because the comma is required.

That check is a heuristic. Overlapping alternatives such as `(a|aa)+$` and
patterns like `(x+x+)+y` pass it.

**The time limit during the run.** Every search runs in a helper process: the
same Python interpreter, started with `-I -c` and a few lines of
standard-library code, talking over its standard input and output. If a search
has not answered after `--regex-timeout` seconds (default 2), the helper is
killed, the example is recorded with the error `MetricError: regex_match gave
up after 2 s ...`, it counts as 0 for every metric, and the run goes on with a
new helper. This is the same on Linux, macOS and Windows; it uses no signals.

- One helper is started when the first search needs it, and one more for each
  further worker thread that searches at the same moment. They end with the
  program.
- The clock starts when a running helper has the request, so the start of a
  helper is not counted.
- A search that hits the limit costs the whole limit. A dataset where every
  example times out takes `examples x limit / concurrency` seconds.
- `--regex-timeout 0` switches the limit off: searches run in the main process,
  faster, and a runaway pattern hangs the run. Use it for patterns you trust.
- If no helper process can be started (a frozen or embedded interpreter), the
  example is an error that says so; `--regex-timeout 0` is the way out.

The cost, measured on one machine (Intel Core Ultra 9 185H, Linux, Python
3.12; 5000 searches each, 50 for the longest text): 24 µs per search with the
limit against 0.3 µs without on a 50-character output, 126 µs against 67 µs on
10,000 characters, 10.8 ms against 6.5 ms on a million characters, and 14 ms to
start a helper.

## Confidence intervals

The `95% CI` column is a percentile bootstrap: the examples are drawn again
with replacement 1000 times, and the interval holds the middle 95% of the
resulting means. The draws are seeded (`--seed`, default 0), so the same scores
always give the same interval. With a single example there is nothing to
resample and the interval is shown as `n/a` (`null` in `report.json`). The
intervals cover the choice of examples only, not the variation between repeated
runs of a model.

## Files that are written

All three go to `--out-dir`. The folder is checked before the model is called:
if it cannot be created or written to, or a folder named like one of the files
is in the way, the command exits with code 2 straight away. Files are UTF-8.

| File | Content |
| --- | --- |
| `report.json` | The evalbench version, run details, token usage if the model reports it, aggregate scores with their confidence intervals, group means, and for every example the input, references, output, scores, latency, error, metadata, stop reason and whether the output was truncated. |
| `report.md` | The same as a summary and one table row per example. Long cells are cut at 80 characters. |
| `results.jsonl` | A header line with the model, `--system` and `--max-tokens`, then one line per finished example in the order they finished. Written by `run` only. |

`report.json` and `report.md` are written to a temporary name and then moved
into place, so a failed write leaves an earlier report intact.

## Resuming

`evalbench run --resume` continues from the `results.jsonl` in `--out-dir`:

- An example is not sent to the model again if its id is in `results.jsonl`
  with the same input. Its saved output is scored again with the current
  metrics and references, so `--metrics` may differ from the interrupted run.
- Examples whose model call failed are sent to the model again. Examples whose
  scoring failed (an output was saved, with an error) are only scored again.
- The model, `--system` and `--max-tokens` must be the same as in the
  interrupted run. Otherwise the command stops with exit code 2 and leaves the
  file alone.
- Saved results that the current run does not look at, because of `--limit` or
  because the example is no longer in the dataset, stay in the file. The result
  of an example whose input changed is replaced.
- Without `--resume`, a run starts from nothing and replaces `results.jsonl`.
- After Ctrl-C, requests that are already in flight are allowed to finish
  (at most `--concurrency` of them) and are saved. The exit code is 130.
- A last line that was cut off when the process was killed is ignored.

The progress lines look like `[3/500] q3: ok (2.1 s)` and go to stderr.

## Using it from Python

The modules, in the order a run uses them:

| Module | Responsibility |
| --- | --- |
| `evalbench.dataset` | `load_jsonl(path, limit=None)` returns `Example` objects. Raises `DatasetError`. |
| `evalbench.models` | The `Model` protocol (`name`, `generate(prompt)`), `EchoModel`, `RuleModel`, `AnthropicModel`, `build_model(spec)`. A model may also offer `generate_detailed(prompt)` returning a `Generation` (text, stop reason, truncated flag, token counts). |
| `evalbench.metrics` | The five metric functions `(prediction, reference) -> float`, `resolve_metrics(names)`, `normalize(text)`, `set_regex_timeout(seconds)`. Raises `MetricError`. |
| `evalbench.regex_worker` | The helper processes behind the regex time limit. |
| `evalbench.runner` | `run_eval(examples, model, metrics, concurrency=4, ...)` returns a `RunResult`. `on_complete` is called as each example finishes; `completed` takes results to reuse. |
| `evalbench.bootstrap` | `bootstrap_means(scores, confidence=0.95, resamples=1000, seed=0)`. |
| `evalbench.partial` | `PartialWriter` and `load_partial` for `results.jsonl`. |
| `evalbench.report` | `write_reports(run, out_dir)`, `render_markdown(run)`. |
| `evalbench.rescore` | `rescore_report(path, metrics)`. |
| `evalbench.compare` | `load_report(path)`, `compare_reports(old, new)`, `render_comparison(comparison)`. |
| `evalbench.gate` | `parse_thresholds`, `missed_thresholds`. |

`generate` may be called from several threads at once. The regex time limit is
a setting of the whole process: `set_regex_timeout(None)` switches it off.
The package ships a `py.typed` marker.
