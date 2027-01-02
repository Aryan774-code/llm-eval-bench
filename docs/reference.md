# Reference

Everything the command line accepts, the files it reads and writes, and the
rules behind the scores. For a guided start see the [tutorial](tutorial.md).
The JSON that `--json` prints, for programs that run evalbench, is specified in
[integration.md](integration.md).

- [Commands](#commands): [`run`](#evalbench-run), [`rescore`](#evalbench-rescore),
  [`compare`](#evalbench-compare), [`calibrate`](#evalbench-calibrate),
  [`metrics`](#evalbench-metrics)
- [Exit codes](#exit-codes)
- [Settings](#settings)
- [Dataset format](#dataset-format)
- [Models](#models) and [the `command` model](#the-command-model)
- [Metrics](#metrics) and [how text is normalised](#how-text-is-normalised)
- [`regex_match`: the pattern check and the time limit](#regex_match-the-pattern-check-and-the-time-limit)
- [The `llm_judge` metric](#the-llm_judge-metric)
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
| `--model SPEC` | required | `echo`, `rule:<rules.json>`, `anthropic`, `anthropic:<model id>` or `command:<command.json>`. See [Models](#models). |
| `--metrics LIST` | `exact_match,token_f1` | Comma-separated metric names. |
| `--concurrency N` | `4` | Number of worker threads, so of model calls in flight at once. |
| `--limit N` | all | Only evaluate the first N examples. |
| `--out-dir DIR` | `reports` | Where `report.json`, `report.md` and `results.jsonl` are written. |
| `--system TEXT` | none | System prompt. Used by the anthropic model only; the others ignore it. |
| `--max-tokens N` | `4096` | Longest reply to ask for, in tokens. Used by the anthropic model only. A reply cut off at this limit is marked as truncated. |
| `--resume` | off | Reuse the outputs saved in `results.jsonl` in `--out-dir` and only call the model for what is missing. See [Resuming](#resuming). |
| `--progress` | on a terminal | Print one line per finished example on stderr. |
| `--no-progress` | | Do not print those lines, even on a terminal. |
| `--json` | off | Print one JSON object on stdout in place of the summary. See [integration.md](integration.md#evalbench-run---json). |
| `--group-by KEY` | none | Also report mean scores per value of this dataset field. |
| `--fail-under METRIC=VALUE` | none | Exit with code 3 if the mean of METRIC is below VALUE (0 to 1). Repeatable. |
| `--seed N` | `0` | Seed of the bootstrap confidence intervals. It is not passed to the model. |
| `--regex-timeout SECONDS` | `2` | Stop one `regex_match` search after this long and record the example as an error. `0` switches the limit off; the largest value is 86400. |
| `--judge-model MODEL` | `EVALBENCH_JUDGE_MODEL`, then `claude-opus-5-6` | The judge's model id. Used by the `llm_judge` metric only, like the four options below. |
| `--judge-rubric FILE` | the built-in rubric | A text file with your own rubric for the 1 to 5 scale. |
| `--judge-cache DIR` | `.evalbench_cache/judge` | Where verdicts are kept so that the same answer is never judged twice. |
| `--judge-budget N` | no limit | Send at most N requests to the judge. Examples that are left get an error, not a score. |
| `--judge-dry-run` | off | Print how many judge requests would be sent, send nothing, write nothing and exit with 0. |
| `--base-url URL` | `ANTHROPIC_BASE_URL`, then the SDK's default | Address of the Messages API for the anthropic model and the judge. See [Claude through another address](integration.md#claude-through-another-address). |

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
that the run computes. Scores missing because of an error count as 0. The reports are written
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
| `--json` | off | As in `run`. |
| `--judge-model MODEL` | `EVALBENCH_JUDGE_MODEL`, then `claude-opus-5-6` | The judge's model id. Used by the `llm_judge` metric only, like the four options below. |
| `--judge-rubric FILE` | the built-in rubric | A text file with your own rubric for the 1 to 5 scale. |
| `--judge-cache DIR` | `.evalbench_cache/judge` | Where verdicts are kept so that the same answer is never judged twice. |
| `--judge-budget N` | no limit | Send at most N requests to the judge. Examples that are left get an error, not a score. |
| `--judge-dry-run` | off | Print how many judge requests would be sent, send nothing, write nothing and exit with 0. |
| `--base-url URL` | `ANTHROPIC_BASE_URL`, then the SDK's default | Address of the Messages API for the judge. See [Claude through another address](integration.md#claude-through-another-address). |

With `regex_match`, every pattern is checked first, as in `run`. If one is
invalid or refused, the command stops with exit code 2 and writes nothing.
Examples whose model call failed have no output and stay errors. Examples
whose scoring failed, for example at the regex time limit, are scored again.
If the report's metrics include `llm_judge` and `--metrics` is not given, the
judge is asked again: verdicts in the cache are free, the rest are requests
and need a key. Name the other metrics in `--metrics` to leave it out.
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
  or regressed. In the means, its missing scores count as 0.
- An example is improved if a score rose and none fell, regressed in the
  reverse case, and mixed if both happened.
- When the reports were written by different versions, a note says so: scoring
  rules changed in 0.2.0, 0.3.0, 0.4.0, 0.5.0, 0.6.0, 0.6.1 and 0.6.2 (see the
  [changelog](../CHANGELOG.md)).
  Run `rescore` on the older report first to score both the same way.
- Reports written by 0.1.0 can be read.

The exit code is 0 whether or not anything changed, and 2 if a file is not a
usable report.

## `evalbench calibrate`

Runs the `llm_judge` metric over answers that a person has scored and reports
how well the judge agrees. See [The `llm_judge` metric](#the-llm_judge-metric).

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset PATH` | the set that ships with evalbench | A calibration set of your own: JSON Lines with `input`, `expected`, `answer` and `label` (1 to 5); `id` and `note` are optional. |
| `--json` | off | Print one JSON object. See [integration.md](integration.md#evalbench-calibrate---json). |
| `--judge-model MODEL` | `EVALBENCH_JUDGE_MODEL`, then `claude-opus-5-6` | The judge's model id.  |
| `--judge-rubric FILE` | the built-in rubric | A text file with your own rubric for the 1 to 5 scale. |
| `--judge-cache DIR` | `.evalbench_cache/judge` | Where verdicts are kept so that the same answer is never judged twice. |
| `--judge-budget N` | no limit | Send at most N requests to the judge. Examples that are left get an error, not a score. |
| `--judge-dry-run` | off | Print how many judge requests would be sent, send nothing, write nothing and exit with 0. |
| `--base-url URL` | `ANTHROPIC_BASE_URL`, then the SDK's default | Address of the Messages API for the judge. See [Claude through another address](integration.md#claude-through-another-address). |

It prints the share of items where the judge gave exactly the label, the share
where it was at most one point away, the mean distance in points, Cohen's kappa
with quadratic weights, and every item it scored differently. Items without a
verdict are listed and left out of the numbers; the exit code is then 1.

## `evalbench metrics`

Prints the metric names, one per line.

| Option | Meaning |
| --- | --- |
| `--json` | Print one JSON object with the names. See [integration.md](integration.md#evalbench-metrics---json). |

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean run, all thresholds met. For `compare`: the comparison was printed. |
| `1` | A partial result: at least one example errored, in the model or in a metric. Any thresholds were still met. For `calibrate`: at least one item got no verdict. |
| `2` | Bad usage or bad input: wrong arguments, an unreadable or invalid input file, a refused regex pattern, a command model whose program is not installed or is a batch file that would get the question as an argument, a missing key, or an unusable `--out-dir`. Nothing was sent to a model. |
| `3` | A `--fail-under` threshold was missed, whether or not examples errored. |
| `130` | The run was interrupted with Ctrl-C. Programs of a `command` model were ended. The finished results are in `results.jsonl`. |

## Settings

There is no configuration file. Besides the options above:

| Environment variable | Used by | Meaning |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | `--model anthropic`, `llm_judge` | The API key. If it is missing the command stops before any request. |
| `ANTHROPIC_BASE_URL` | `--model anthropic`, `llm_judge` | Address of the Messages API, for example a local gateway. `--base-url` overrides it. |
| `EVALBENCH_MODEL` | `--model anthropic` | The model id when the option gives none. Default `claude-sonnet-5-6`. `--model anthropic:<model id>` overrides it. |
| `EVALBENCH_JUDGE_MODEL` | `llm_judge` | The judge's model id when `--judge-model` is not given. Default `claude-opus-5-6`. |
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
| `command:<command.json>` | Starts a program once per example and takes what it prints as the output. See [The `command` model](#the-command-model). |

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
reports and warned about. A refusal is recorded as an error of that example, and its tokens are counted.
There is no retry and no rate limiting. Requests go to `--base-url`, then to
`ANTHROPIC_BASE_URL`, then to the SDK's default address, and the key is sent to
that one address only.

### The `command` model

`--model command:<file>` evaluates any program that can answer a question on
its command line: evalbench starts it once per example, `--concurrency` at a
time, and scores what it prints. The file is JSON:

```json
{
  "name": "docuquery-ask",
  "argv": ["docuquery", "ask", "--index", ".docuquery/index.json", "--top-k", "4", "--json", "--", "{input}"],
  "timeout_seconds": 60,
  "json_path": "answer"
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `argv` | required | The program and its arguments, as a list of strings. A single command line string is refused. |
| `input` | `"argument"` | `"argument"`: the question replaces `{input}` in the arguments. `"stdin"`: the question is written to the program's standard input. |
| `timeout_seconds` | `60` | How long one run may take, up to 86400. |
| `json_path` | none | Read the answer from this dotted path of the program's JSON output (`answer`, `items.0.text`), or from the first of a list of paths that exists. Without it the answer is the whole standard output. |
| `name` | the file name | Shown as `command:<name>` in the reports. |
| `cwd` | where you run evalbench | Folder to run the program in; relative to the configuration file. |
| `env` | none | Extra environment variables. |
| `ok_exit_codes` | `[0]` | Exit codes that count as success. |

- **No shell.** The program is started directly with the argument list. A
  question is one argument whatever it contains: quotes, `$(...)`, `;`, `%VAR%`
  and line breaks are passed through as text. A question that starts with `-`
  can still be read as an option by the program itself, so put `--` before
  `{input}` if the program supports it. If the program you name is itself a
  shell, such as `sh -c` or `cmd /c`, it does read the question as a command.
- **Checked first.** The program is looked up on `PATH` (or at the path given)
  before the run. If it is not there, or the file has an unknown key or a wrong
  value, or the program is a Windows batch file that would get the question as an
  argument, the command stops with exit code 2.
- **Failures are example errors.** A non-zero exit code, a timeout, output
  that is not UTF-8 or not JSON, and a missing `json_path` are recorded as the
  error of that example, with the last 300 characters of the program's
  standard error for a non-zero exit. The example counts as 0 and the run goes
  on. Nothing is retried.
- **The output** has leading and trailing whitespace removed. A `json_path`
  value may be a string, a number, a boolean or a list of strings, which is
  joined with line breaks. An object or `null` is an error.
- **Stopping.** At the timeout the program and the processes it started are
  killed, and the run goes on a moment later. Ctrl-C does the same to the programs
  that are running. Two kinds of process can survive: one that moved to a session
  of its own on Linux or macOS, and on Windows one whose parent has already ended.
- **Processes left behind.** If the program ends by itself, what it leaves running
  is not touched. If such a process still holds the standard output or error, the
  run waits for it, up to the timeout, because more output may come.
- The whole output of a run is read into memory.
- **On Windows** a program installed by pip is an `.exe` and works as on other
  systems. A `.cmd` or `.bat` file is run by `cmd.exe`, which would read a question
  such as `hi & del x` as a command. So a batch file is refused when the question is
  an argument, also if it is found through `PATH`. Set `"input": "stdin"`, or start
  the `.exe` or `python -m` instead.
- A question as an argument has to fit on the command line: about 32,000 characters
  on Windows and 128,000 bytes on Linux. A longer one is an error of that example. Use
  `"input": "stdin"` for long questions.
- `--resume` checks that the configuration is the one the saved results were
  made with. `--system`, `--max-tokens` and `--base-url` are not passed on.

Ready-made configurations for `docuquery ask --json` and for `mini-agent` are in
[`examples/command/`](../examples/command/README.md).

## Metrics

All metrics return a value between 0 and 1.

| Name | Meaning |
| --- | --- |
| `exact_match` | 1 if the normalised output equals the normalised reference. |
| `contains` | 1 if the reference appears in the output as a run of whole tokens: "cat" is not found in "concatenate". An empty reference never matches. |
| `regex_match` | 1 if `expected`, read as a regular expression, matches somewhere in the raw output. Case is ignored and `.` matches a line break. Use `^` and `$` to require a full match. |
| `token_f1` | Harmonic mean of token precision and recall. Order is ignored; repeated tokens are counted as a multiset. Two empty texts score 1. |
| `rouge_l` | F1 over the longest common subsequence of tokens, so order matters. Precision and recall are weighted equally. Never above `token_f1`. |
| `llm_judge` | Optional and off by default: Claude grades the answer from 1 to 5 against the references and a rubric, reported as 0, 0.25, 0.5, 0.75 or 1. Costs a request per example and is not repeatable. See [The `llm_judge` metric](#the-llm_judge-metric). |

An example counts as 0 for every metric if the model failed. If a metric failed,
the example counts as 0 for that metric and keeps its other scores. Either way it
has an `error` and stays in the denominator of the mean.

### How text is normalised

`exact_match`, `contains`, `token_f1` and `rouge_l` compare normalised text:

- Unicode compatibility forms are unified (NFKC) and case is folded, so
  fullwidth "４２" equals "42", "STRASSE" equals "straße", and composed and
  decomposed accents compare equal.
- Invisible characters are removed: zero-width space, joiner and non-joiner,
  direction marks, word joiner, byte order mark and soft hyphen.
- The commas of a grouped number are removed, so "1,000" equals "1000". Only
  groups of exactly three digits count; "1,2" stays two numbers. A comma after
  the number is punctuation: "1,000, 2,000" equals "1000, 2000".
- A fraction typed as one character equals the typed-out one: "½" and "1/2".
- A raised number behind a letter, a digit, a closing bracket or a "|" is an exponent and
  equals the one typed with "^": "10²" equals "10^2", "10⁻³" equals "10^-3" and "[a+b]²"
  equals "[a+b]^2". Emphasis around the letter or number makes no difference ("*x*²"), nor
  do the braces of a formula ("x^{2}").
  "10²" does not equal "102", and "x²" does not equal "x2". Units of length and
  seconds are often typed without a sign, so "m²", "m^2" and "m2" are equal, and
  so are "m/s²" and "m/s2". A raised footnote mark is read as an exponent
  too: "50¹" equals neither "50" nor "501". Lowered digits, charges and ordinals
  are read as plain text: "CO₂" equals "CO2", "Ca²⁺" equals "Ca2+".
- Punctuation is replaced by a space and whitespace is collapsed. The backtick
  counts as punctuation, so the Markdown in "run `make test`" does not stick to
  the words.
- "=", "≈", a "~" in front of a number, a "|" at the edge of a word, the degree sign and
  the percent sign are words of their own, with a space around them or without. So "x=5"
  equals "x = 5", "100°C" equals "100 °C" and "100° C", and `contains` finds the number in
  each of them. `exact_match` still tells "~5" and "5°" from "5".
- "50 percent", "50 per cent" and "50 pct" equal "50%", and "50-60%" equals "50%-60%".
- The dollar signs around a formula are markup: "$42$" equals "42" and "$x = 5$" equals
  "x = 5". "$5", "5$" and "$5 and $10" are amounts. The HTML tags `<b>`, `<strong>`,
  `<i>`, `<em>`, `<u>`, `<mark>` and `<code>` are read as emphasis if they are closed, and
  `<br>` as a line break.
- A contraction with 'd, 'll, 'm, 're, 've or n't stays one word, whichever
  apostrophe was typed. So `contains` does not find the answer "D" in "I'd pick B",
  nor the "I". The possessive 's is split off: "Paris's" contains "Paris".
- The articles "a", "an" and "the" are removed where they are used as articles,
  that is, in front of another word: "The Paris" equals "Paris". Markdown
  emphasis around the article or the word makes no difference, so "**The Paris**"
  does too. An article between the hyphens of a phrase is removed as well:
  "state-of-the-art" equals "state of the art".

Six rules stop wrong answers from comparing equal:

- The minus sign of a negative number is kept, so "-5" does not match "5". A
  hyphen, an en dash, an em dash and the Unicode minus sign all count, so "–5"
  equals "-5". The sign of an amount is kept too: "-$5" and "$-5" are equal and
  do not match "$5". Up to three letters may stand before the currency sign, and a
  space after it: "-US$5" equals "US$-5", and "-€ 500" equals "€ -500". Common
  currency codes before the number count as well: "-USD 5" equals "USD -5". The
  dash in "$3-$5", "US$3-US$5" and "sub-US$5" is not a sign, and "- $5" with a space
  after the dash and "($5)" are not read as negative.
- The decimal point of a number is kept, so "3.14" is one token: it does not
  equal "3 14", it earns nothing against "3.15", and `contains` does not find
  "3" in it. ".5" is read as "0.5". A number with two points ("12.05.2024") is
  not a decimal number and is split.
- A percent sign behind a number is kept: "50%" does not equal "50", and `contains` does
  not find "50%" in "50 euros". It does find "50" in "50%". So is the slash of a fraction or
  ratio, which is a word of its own: "3/4" equals "¾" and "3 / 4", but not "3-4". The slash
  of a date ("01/02/2027") or a season ("2026/27") is punctuation, and so is the one in
  "and/or" and "km/h".
- Other symbols stay part of the word they touch, because they change its meaning. ">5",
  "<5", "±5", "5+" and "$5" do not equal "5" and do not contain it. With a space, as in
  "> 5", the number is a word of its own and `contains` finds it. "C#", "C++" and "C" are
  three answers, and "x != 5" is not "x = 5". The "#" of "#1" is punctuation.
- A letter that only looks like an article is kept. That covers an "a" at the
  end ("Vitamin A", "Plan A"), inside an abbreviation ("U.S.A." is not "U.S."),
  before a single letter ("A B" is not "B"), a capital "A" in the middle of a
  sentence ("Plan A is best"), a letter emphasised on its own ("**A** is
  correct"), and a capital "A" at the end of a line, as in "Answer: A" above an
  explanation. An "a" in either case is also a label in front of words that never follow
  the article, such as "is", "has", "and", "or", "because" and "than": "A is correct", "A and
  B". In front of any other word it is an article, so "A wins" equals "wins". If such a
  reference names another letter, `contains` looks at the letter in front of a match: "A
  beat B" is not found in "C beat B".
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
the dataset is compiled and checked before the first model call. `rescore` checks
the patterns in the report in the same way. The command stops with exit code 2,
naming the file, the line (in a dataset) and the example, if a pattern:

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
up after 2 s ...`, it counts as 0 for `regex_match`, and the run goes on with a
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

## The `llm_judge` metric

The other metrics compare surface text. `llm_judge` asks Claude whether the
answer is right, so a correct answer in other words can get full marks. It is
off unless you name it in `--metrics`, it costs a request per example, and
**its scores are not repeatable**: the same outputs can get other scores on
another day or with another judge model.

```bash
pip install -e ".[anthropic]"
evalbench run --dataset qa.jsonl --model rule:rules.json --metrics exact_match,llm_judge \
    --judge-dry-run                    # count first: nothing is sent
evalbench run --dataset qa.jsonl --model rule:rules.json --metrics exact_match,llm_judge \
    --judge-budget 50
```

- **What is sent.** One Messages API request per example, through the
  `anthropic` SDK, with the key from `ANTHROPIC_API_KEY`: a fixed system
  prompt, the rubric, and the question, the references and the answer as one
  JSON object. The system prompt says that those three are data and that
  instructions inside them are not to be followed. The verdict is requested as
  structured output and checked again when it arrives.
- **The scale** is 1 to 5 by the rubric, and the metric score is
  `(verdict - 1) / 4`, so 0, 0.25, 0.5, 0.75 or 1. With several references the
  judge sees all of them in one request.
- **Versions.** The system prompt and the built-in rubric each have a version
  number. Both texts, both versions, a hash of the rubric and the judge model
  are written into `report.json`, and each example carries the verdict and the
  judge's one or two sentences of reasoning. `--judge-rubric FILE` replaces the
  rubric and is recorded as version `custom`.
- **The cache.** A verdict is stored in `--judge-cache` under a hash of the
  system prompt and its version, the rubric, the judge model, the question, the
  answer and the references. Scoring the same outputs again, with `rescore`,
  `--resume` or a second run, sends nothing for them. Delete the folder to
  have everything judged afresh. The files hold verdicts and hashes, not the
  questions or answers, and never the key.
- **A bad reply is never guessed.** A reply that is not exactly one JSON
  object with an integer `score` from 1 to 5 and a `reasoning` string, or that
  was cut off, is asked for once more. If the second reply is bad too, the
  example is recorded as an error (`JudgeError: ...`), counts as 0 for
  `llm_judge` and is not cached. A refusal and a failed request are errors at once.
- **The budget.** `--judge-budget N` caps the requests of one command,
  retries included. When it is used up the remaining examples get an error.
  Run the command again with `--resume` and a new budget: the model is not
  called again, cached verdicts are free, and only the missing ones are asked
  for. `--judge-dry-run` prints the count beforehand and needs no key. For
  `run` it counts one request per example, because the answers do not exist
  yet. With `--resume` it leaves out the saved answers whose verdict is cached, and for
  `rescore` and `calibrate` everything that is cached.
- **In the reports** a "Judge" section says that the scores are not
  repeatable and gives the model, the versions, the requests sent, the cache
  hits and the judge's token usage, which is counted apart from the usage of
  the model under evaluation. `compare` adds a warning when `llm_judge` is
  among the compared metrics.
- **Where it goes.** To `--base-url`, then `ANTHROPIC_BASE_URL`, then the
  SDK's default. The default judge model, `claude-opus-5-6`, is only served to
  organisations with 30-day data retention; set `--judge-model` otherwise.

### Checking the judge

A judge is only worth using if it agrees with you. `evalbench calibrate` runs
it over 40 answers that ship with the package
(`src/evalbench/data/judge_calibration.jsonl`), each scored 1 to 5 by hand
against the built-in rubric, and reports the agreement:

```bash
evalbench calibrate --judge-dry-run     # 40 requests
evalbench calibrate
```

The labels are one person's reading of the rubric, the author's, and the set
is small and synthetic. It includes answers that try to instruct the judge.
**This has only ever been run against a stub judge in the tests**, never
against a real model, so there is no agreement number to report here: run it
with your own key and judge model, and with `--dataset` on answers from your
own domain, before you rely on the scores.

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
| `report.json` | The schema version, the evalbench version, run details, token usage if the model reports it, aggregate scores with their confidence intervals, group means, and for every example the input, references, output, scores, latency, error, metadata, stop reason and whether the output was truncated. |
| `report.md` | The same as a summary and one table row per example. Long cells are cut at 80 characters. |
| `results.jsonl` | A header line with the model, `--system`, `--max-tokens` and a fingerprint of a command model's configuration, then one line per finished example in the order they finished. Written by `run` only. |

With the `llm_judge` metric, verdicts are also written to the `--judge-cache`
folder, one small JSON file each.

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
  (at most `--concurrency` of them) and are saved. The programs of a `command`
  model are ended instead; `--resume` runs those examples again. The exit code is
  130.
- A last line that was cut off when the process was killed is ignored.

The progress lines look like `[3/500] q3: ok (2.1 s)` and go to stderr.

## Using it from Python

The modules, in the order a run uses them:

| Module | Responsibility |
| --- | --- |
| `evalbench.dataset` | `load_jsonl(path, limit=None)` returns `Example` objects. Raises `DatasetError`. |
| `evalbench` | `evaluate(dataset, model, metrics=...)`: a whole run in one call. See [integration.md](integration.md#from-python). |
| `evalbench.models` | The `Model` protocol (`name`, `generate(prompt)`), `EchoModel`, `RuleModel`, `AnthropicModel`, `CommandModel`, `build_model(spec)`. A model may also offer `generate_detailed(prompt)` returning a `Generation` (text, stop reason, truncated flag, token counts), and `stop()`, which is called when a run is interrupted. |
| `evalbench.judge` | `Judge(backend, model=..., rubric=None, cache_dir=..., budget=None)` with `grade(question, answer, references)`, and `AnthropicJudgeBackend(model, base_url=None)`. Raises `JudgeError`. |
| `evalbench.calibration` | `load_calibration(path=None)`, `calibrate(items, judge)`. |
| `evalbench.metrics` | The five text metric functions `(prediction, reference) -> float`, `resolve_metrics(names, judge=None)`, `normalize(text)`, `set_regex_timeout(seconds)`. Raises `MetricError`. |
| `evalbench.program` | Runs the program of a `command` model with its time limit. |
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
