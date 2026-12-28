# llm-eval-bench

A small evaluation harness for LLM outputs. It reads a JSONL dataset of
`input` / `expected` pairs, runs a model over it with a thread pool, scores
every output with one or more metrics, and writes a Markdown and a JSON report.

The metrics are implemented from scratch and the package has no runtime
dependencies outside the Python standard library. Two offline models are
included so the harness can be run and tested without network access. An
optional adapter evaluates Claude through the official `anthropic` SDK.

## Why

When a prompt or a model changes, "it looks better" is not a measurement. I
wanted the smallest tool that turns that into numbers I can compare between
runs, and I wanted to write the metrics myself so I know exactly what a score
of 0.6 means. Token F1 and ROUGE-L are short algorithms, and implementing them
makes their blind spots obvious (see [Limitations](#limitations)).

## How it works

```
 dataset.jsonl --> dataset.py --> [Example, ...]
                                        |
                  models.py             v
        Model protocol  ---------->  runner.py   thread pool, per-example
        - EchoModel                     |        results, errors captured
        - RuleModel                     |
        - AnthropicModel (optional)     v
                  metrics.py  ---->  scores per example + mean per metric
                  bootstrap.py ->    + confidence interval per mean
                                        |
                                        v
                  partial.py  ---->  results.jsonl, one line per finished example
                                        |
                                        v
                                    report.py --> report.json, report.md
                                                      |
                  another report.json ----------->  compare.py --> what changed
                  rescore.py: report.json + metrics --> a new report, no model calls
```

| Module | Responsibility |
| --- | --- |
| `dataset.py` | Loads and validates JSONL. Errors name the file and line. |
| `metrics.py` | `exact_match`, `token_f1`, `rouge_l`, `regex_match`, `contains`, and the registry. |
| `models.py` | The `Model` protocol and its three implementations. |
| `runner.py` | Runs examples concurrently, keeps dataset order, records errors per example, groups means. |
| `partial.py` | Saves each result as it finishes (`results.jsonl`) and reads it back for `--resume`. |
| `rescore.py` | Scores the outputs of an existing `report.json` again. |
| `bootstrap.py` | Seeded bootstrap confidence intervals for the mean scores. |
| `report.py` | Renders the run as JSON and Markdown. |
| `compare.py` | Compares two `report.json` files example by example. |
| `gate.py` | Parses and checks `--fail-under` thresholds. |
| `cli.py` | The `evalbench` command. |

### Dataset format

One JSON object per line. `expected` is a string or a list of acceptable
strings; with a list, each metric takes the best score over the references.
`id` is optional and defaults to the line number. Set it if you plan to compare
runs: line numbers shift when a line is inserted. The file must be UTF-8; blank
lines and a leading byte order mark are ignored. Any other field, such as
`topic` below, is kept as metadata: it is copied into `report.json` and can be
used with `--group-by`.

```json
{"id": "capital-france", "input": "What is the capital of France?", "expected": "Paris", "topic": "geography"}
{"id": "boiling-point", "input": "At what temperature in Celsius does water boil at sea level?", "expected": ["100", "100 degrees Celsius"], "topic": "science"}
```

### Metrics

All metrics return a value between 0 and 1. The text metrics compare
normalised text:

- Unicode compatibility forms are unified (NFKC) and case is folded, so
  fullwidth "４２" equals "42", "STRASSE" equals "straße", and composed and
  decomposed accents compare equal.
- Invisible characters are removed: zero-width space, joiner and non-joiner,
  direction marks, word joiner, byte order mark and soft hyphen.
- The commas of a grouped number are removed, so "1,000" equals "1000". Only
  groups of exactly three digits count; "1,2" stays two numbers.
- Punctuation is removed and whitespace collapsed.
- The articles "a", "an" and "the" are removed where they are used as articles,
  that is, in front of another word: "The Paris" equals "Paris".

Three rules stop wrong answers from comparing equal:

- The minus sign of a negative number is kept, so "-5" does not match "5". A
  hyphen, an en dash, an em dash and the Unicode minus sign all count, so "–5"
  equals "-5".
- A letter that only looks like an article is kept. That covers an "a" at the
  end ("Vitamin A", "Plan A"), inside an abbreviation ("U.S.A." is not "U.S."),
  before a single letter ("A B" is not "B"), and a capital "A" in the middle of
  a sentence ("Plan A is best").
- A reference that consists only of articles or punctuation, such as the
  operator "%", is compared with them kept. Otherwise nothing of it would be
  left and an empty output would match.

| Name | Meaning |
| --- | --- |
| `exact_match` | 1 if the normalised output equals the normalised reference. |
| `contains` | 1 if the reference appears in the output as a run of whole tokens. |
| `regex_match` | 1 if `expected`, read as a regular expression, matches the raw output (case-insensitive). |
| `token_f1` | Harmonic mean of token precision and recall. Order is ignored; repeated tokens are counted as a multiset. |
| `rouge_l` | F1 over the longest common subsequence of tokens, so order matters. Precision and recall are weighted equally. |

#### `regex_match` and slow patterns

Python's regex engine backtracks. A pattern such as `(a+)+$` takes time that
doubles with every extra character of an output that does not match: on 27
characters it took more than five seconds. Two checks guard a run against that:

- A pattern may be at most 1000 characters long.
- A repeat (`*`, `+`, `{n,}`, or `{n,m}` with m above 10) must not wrap another
  such repeat unless something required separates the rounds. `(a+)+`,
  `(\w+\s?)*` and `(a+|b)+` are refused. `(\d+,)*\d+` is fine, because the comma
  is required.

With `--metrics regex_match`, every pattern in the dataset is compiled and
checked before the first model call. A pattern that is invalid or refused stops
the run with exit code 2 and the file and line of the example.

The guard catches the common exponential shapes. It is not a proof: overlapping
alternatives such as `(a|aa)+$` and patterns like `(x+x+)+y` get through. There
is no time limit on a match, so only run datasets whose patterns you trust.

### Models

```python
class Model(Protocol):
    name: str
    def generate(self, prompt: str) -> str: ...
```

| `--model` value | Class | Behaviour |
| --- | --- | --- |
| `echo` | `EchoModel` | Returns the input unchanged. |
| `rule:<rules.json>` | `RuleModel` | Returns the response of the first regex rule that matches the input, or a default. |
| `anthropic` / `anthropic:<model id>` | `AnthropicModel` | One Messages API request per example. |

Any object with a `name` and a `generate` method can be passed to
`run_eval` from Python. A model may also offer `generate_detailed(prompt)`
returning an `evalbench.models.Generation` (text, stop reason, truncated flag,
token counts). The runner uses it when it is there, and that is how truncation
and token usage reach the report.

## Install

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Aryan774-code/llm-eval-bench.git
cd llm-eval-bench
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
```

For the optional Claude adapter:

```bash
pip install -e ".[anthropic]"
```

## Usage

The repository ships a sample dataset of eight questions
(`examples/qa_sample.jsonl`) and a rule file (`examples/rules.json`) whose
answers are deliberately imperfect: some are exact, some are correct but
wordy, one is wrong and one question has no rule. The output below is copied
from a real run on Linux with Python 3.14.

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --metrics exact_match,token_f1,rouge_l,contains
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
token_f1     0.607  [0.315, 0.875]
rouge_l      0.607  [0.315, 0.875]
contains     0.625  [0.250, 1.000]

Wrote reports/report.json
Wrote reports/report.md
```

These numbers describe a hand-written rule file, not a language model. They
are here to show what the tool prints.

The per-example table from the generated `reports/report.md`:

| ID | Input | Expected | Output | exact_match | token_f1 | rouge_l | contains |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| capital-france | What is the capital of France? | Paris | Paris | 1.000 | 1.000 | 1.000 | 1.000 |
| capital-japan | What is the capital of Japan? | Tokyo | The capital of Japan is Tokyo. | 0.000 | 0.333 | 0.333 | 1.000 |
| addition | What is 12 + 30? | 42 | 42 | 1.000 | 1.000 | 1.000 | 1.000 |
| boiling-point | At what temperature in Celsius does water boil at sea level? | 100 / 100 degrees Celsius | Water boils at 100 degrees Celsius. | 0.000 | 0.667 | 0.667 | 1.000 |
| author | Who wrote Pride and Prejudice? | Jane Austen | Jane Austen | 1.000 | 1.000 | 1.000 | 1.000 |
| red-planet | Which planet is known as the Red Planet? | Mars | Venus | 0.000 | 0.000 | 0.000 | 0.000 |
| antonym | What is the opposite of hot? | cold | I don't know. | 0.000 | 0.000 | 0.000 | 0.000 |
| primes | List the first three prime numbers. | 2, 3, 5 | 2, 3 and 5 | 0.000 | 0.857 | 0.857 | 0.000 |

The table shows why one metric is rarely enough. "The capital of Japan is
Tokyo." is a correct answer that scores 0 on exact match and 1 on `contains`.

`report.json` holds the same data in full: the evalbench version that wrote it,
run details, token usage if the model reports it, aggregate scores with their
confidence intervals, and for every example the input, references, output,
scores, latency, error, metadata and whether the output was truncated.

`evalbench` and `python -m evalbench` are the same command.

An example that errored, in the model or in a metric, counts as 0 for every
metric. It stays in the denominator, so failures lower the mean instead of
disappearing from it.

### Confidence intervals

The `95% CI` column is a percentile bootstrap: the examples are drawn again with
replacement 1000 times, and the interval holds the middle 95% of the resulting
means. The intervals above are wide because eight examples say little.

The draws are seeded (`--seed`, default 0), so the same scores always give the
same interval. With a single example there is nothing to resample and the
interval is shown as `n/a` (`null` in `report.json`).

### Scores per group

`--group-by KEY` adds the mean of every metric for each value of a dataset
field. The sample dataset has a `topic` field:

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --group-by topic
...
topic       examples  errors  exact_match  token_f1
----------  --------  ------  -----------  --------
geography          2       0        0.500     0.667
maths              2       0        0.500     0.929
science            2       0        0.000     0.333
literature         1       0        1.000     1.000
language           1       0        0.000     0.000
```

The same table is in `report.md`, and `report.json` has it under `groups`.
Examples without the field are grouped as `(missing)`. A value that is not a
string is shown in its JSON form (`3`, `true`). Groups get no confidence
interval; with one or two examples each, as here, a group mean says very little.

### Progress, partial results and resuming

While a run is going, every finished example is appended to `results.jsonl` in
`--out-dir` and flushed to disk, in the order the examples finish. If the run is
interrupted with Ctrl-C, or the process is killed, that file keeps what was done:

```console
$ evalbench run --dataset big.jsonl --model anthropic --out-dir reports/big
[1/500] q1: ok (1.9 s)
[2/500] q2: ok (2.3 s)
^C
interrupted: 2 of 500 results are saved in reports/big/results.jsonl; run the same command with --resume to continue
$ evalbench run --dataset big.jsonl --model anthropic --out-dir reports/big --resume
resuming: 2 of 500 examples already done
[3/500] q3: ok (2.1 s)
...
```

That transcript is an illustration; the behaviour is covered by the tests with
a stub model. What `--resume` does:

- An example is skipped if its id is in `results.jsonl` with the same input and
  without an error. Its saved output is scored again with the current metrics
  and references, so `--metrics` may differ from the interrupted run.
- Examples that errored are sent to the model again.
- The model, `--system` and `--max-tokens` must be the same as in the
  interrupted run. Otherwise the command stops with exit code 2 and leaves the
  file alone.
- Without `--resume`, a run starts from nothing and replaces `results.jsonl`.
- After Ctrl-C, requests that are already in flight are allowed to finish
  (at most `--concurrency` of them) and are saved. The exit code is 130.

The progress lines go to stderr. They are on by default when stderr is a
terminal; `--progress` and `--no-progress` force them on or off.

### Scoring a report again

`evalbench rescore report.json` scores the outputs stored in a report again
without calling any model. Use it to add a metric to a run that was expensive,
or to bring an old report up to the current scoring rules before comparing it:

```console
$ evalbench rescore reports/report.json --metrics exact_match,contains
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
contains     0.625  [0.250, 1.000]

Wrote reports/rescored/report.json
Wrote reports/rescored/report.md
```

- `--metrics` defaults to the metrics of the report.
- The new report goes to `--out-dir`, by default a `rescored` folder beside the
  original. The original is never overwritten.
- `--group-by`, `--fail-under` and `--seed` work as in `run`, with the same exit
  codes. `--group-by` needs a report written by 0.2.0 or later, because earlier
  reports did not store the dataset's extra fields.
- Examples whose model call failed have no output and stay errors.
- The new report records the version that wrote the original in `rescored_from`.

### Comparing two runs

`evalbench compare OLD NEW` takes two `report.json` files. Here two answers in
the rule file were edited between the runs: "The capital of Japan is Tokyo."
became "Tokyo", and "Jane Austen" became "Emily Bronte". The mean exact match is
the same in both runs, but two examples changed.

```console
$ evalbench compare reports/old/report.json reports/new/report.json
# Report comparison

|           | Old                      | New                      |
| --------- | ------------------------ | ------------------------ |
| evalbench | 0.2.0                    | 0.2.0                    |
| Model     | rule                     | rule                     |
| Dataset   | examples/qa_sample.jsonl | examples/qa_sample.jsonl |
| Examples  | 8                        | 8                        |
| Errors    | 0                        | 0                        |

## Aggregate scores

Mean over the examples compared (8). An errored one counts as 0.

| Metric      |   Old |   New |  Delta |
| ----------- | ----: | ----: | -----: |
| exact_match | 0.375 | 0.375 | +0.000 |
| token_f1    | 0.607 | 0.565 | -0.042 |

## Examples

- Regressed: 1
- Improved: 1
- Mixed (better on one metric, worse on another): 0
- Unchanged: 6
- Errors that appeared: 0
- Errors that disappeared: 0
- Errors in both: 0
- Added: 0
- Removed: 0
- Same id, different input or references: 0

### Regressed

| ID     | Metric      |   Old |   New |  Delta |
| ------ | ----------- | ----: | ----: | -----: |
| author | exact_match | 1.000 | 0.000 | -1.000 |
| author | token_f1    | 1.000 | 0.000 | -1.000 |

### Improved

| ID            | Metric      |   Old |   New |  Delta |
| ------------- | ----------- | ----: | ----: | -----: |
| capital-japan | exact_match | 0.000 | 1.000 | +1.000 |
| capital-japan | token_f1    | 0.333 | 1.000 | +0.667 |
```

The output is Markdown, so it can be pasted into a pull request. `--json` prints
the same comparison as JSON.

What is and is not compared:

- Examples are matched by `id`. If an id is in both reports but its input or
  references differ, it is listed separately and not scored as a change.
- Deltas cover only the examples that are the same in both reports. When the
  sets differ, each report's mean over its own examples is also shown, without a
  delta.
- Only metrics present in both reports are compared. The others are named.
- An example that errored in either run is listed under errors, not as improved
  or regressed. It still counts as 0 in the means.

Reports written by version 0.1.0, before confidence intervals were added, can be
compared too. The exit code is `0` whether or not anything changed, and `2` if a
file is not a usable report.

Every report records the evalbench version that wrote it. When the two versions
differ, or one report is from before 0.2.0 and has none, `compare` prints a
note: the scoring rules changed in 0.2.0 (see [CHANGELOG.md](CHANGELOG.md)), so
a difference can come from the metric and not the model. Run `evalbench rescore`
on the older report first to score both the same way.

### Failing a CI job on low scores

`--fail-under METRIC=VALUE` can be repeated. If a mean is below its threshold,
the command exits with code `3`. The reports are written either way. The end of
the output for the second run above, with two thresholds added:

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --out-dir reports/new --fail-under exact_match=0.35 --fail-under token_f1=0.7
...
pass  exact_match 0.375 (minimum 0.35)
FAIL  token_f1 0.565476 (minimum 0.7)
```

A mean equal to the threshold passes. The metric must be one that the run
computes and the value must be between 0 and 1; anything else is rejected before
the model is called.

Errored examples count as 0 here too. If the thresholds are met but an example
errored, the exit code is still `1`, so a run with errors never exits with `0`.

### Options for `run`

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset PATH` | required | JSONL dataset. |
| `--model SPEC` | required | `echo`, `rule:<rules.json>`, `anthropic` or `anthropic:<model id>`. |
| `--metrics LIST` | `exact_match,token_f1` | Comma-separated metric names. |
| `--concurrency N` | `4` | Worker threads. |
| `--limit N` | all | Only evaluate the first N examples. |
| `--out-dir DIR` | `reports` | Where `report.json`, `report.md` and `results.jsonl` are written. |
| `--system TEXT` | none | System prompt, used by the anthropic model only. |
| `--max-tokens N` | `4096` | Longest reply to ask for, used by the anthropic model only. |
| `--resume` | off | Reuse the outputs saved in `results.jsonl` and only run what is missing. |
| `--progress` / `--no-progress` | on a terminal | One line per finished example on stderr. |
| `--group-by KEY` | none | Also report means per value of this dataset field. |
| `--fail-under METRIC=VALUE` | none | Exit with code 3 if the mean of the metric is below the value. Repeatable. |
| `--seed N` | `0` | Seed for the confidence intervals. It is not passed to the model. |

`evalbench metrics` lists the metric names.

The output folder is checked before the model is called. If it cannot be
created or written to, or a folder named `report.json`, `report.md` or
`results.jsonl` is in the way, the command exits with code 2 straight away.
The report files are written to a temporary name and then moved into place, so
a failed write leaves an earlier report intact.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | Clean run, all thresholds met. |
| `1` | At least one example errored; any thresholds were still met. |
| `2` | Bad arguments, an unreadable or invalid input file, or an unusable `--out-dir`. |
| `3` | A `--fail-under` threshold was missed, whether or not examples errored. |
| `130` | The run was interrupted. The finished results are in `results.jsonl`. |

### Evaluating Claude

```bash
pip install -e ".[anthropic]"
# set ANTHROPIC_API_KEY in your environment first
evalbench run --dataset examples/qa_sample.jsonl --model anthropic --limit 2 \
    --system "Answer with the shortest possible phrase."
```

- The key is read from `ANTHROPIC_API_KEY`. If it is missing the command stops
  before making any request.
- The model id is read from `EVALBENCH_MODEL` and defaults to
  `claude-sonnet-5-6`. `--model anthropic:<model id>` overrides both.
- Every example is one billed API request. Start with `--limit` to check the
  setup on a couple of examples. Total requests and token usage are printed to
  stderr at the end of the run and stored in `report.json`, per example and in
  total.
- A reply that stops at `--max-tokens` is cut off mid-answer. It is still
  scored, but the example is marked `"truncated": true` in `report.json`, the
  report counts such examples, and a warning is printed. Treat their scores as
  scores of partial answers, and raise `--max-tokens` if there are many.

The test suite exercises this adapter only against a stub client object, so I
have not included sample output or scores for it here.

### Using it from Python

```python
from pathlib import Path

from evalbench.dataset import load_jsonl
from evalbench.metrics import resolve_metrics
from evalbench.models import RuleModel
from evalbench.report import write_reports
from evalbench.runner import run_eval

examples = load_jsonl(Path("examples/qa_sample.jsonl"))
model = RuleModel.from_file(Path("examples/rules.json"))
run = run_eval(examples, model, resolve_metrics(["exact_match", "rouge_l"]), concurrency=2)
print(run.aggregate)
print(run.bootstrap.intervals)
write_reports(run, Path("reports"))
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite runs offline in a few seconds. Metric values are checked against
hand-computed results, the runner is checked for ordering, real parallelism and
error capture, and the CLI is run against the shipped sample dataset. Resuming
is tested by interrupting a run with a stub model. `compare` and `rescore` are
also tested on a report written by version 0.1.0.

The same checks that run in CI:

```bash
ruff check .
mypy src
pytest --cov
python -m build && twine check dist/*
```

## Limitations

- All five metrics compare surface text. A correct answer phrased differently
  from the reference scores low, and a fluent wrong answer that reuses the
  reference's words scores high. There is no semantic or model-graded metric.
- Normalisation is English-centric (it removes "a", "an", "the") and splits on
  whitespace, so it is not suitable for languages without spaces between words.
- Punctuation is replaced by a space before comparison, so "3.14" becomes the
  two tokens "3" and "14". It gets half credit against "3.15" on token F1,
  `contains` finds "3" in it, and ".5" equals "5" on exact match.
- A hyphen or dash directly before a digit counts as a minus sign unless a
  letter, digit or closing bracket precedes it. "pages 3 -5" is therefore read
  as minus five.
- Article removal is a rule of thumb. "A" at the start of an answer is taken as
  an article when a word follows, so "A is correct" loses its "A" and compares
  equal to "is correct". A lowercase "a" used as a label in the middle of a
  sentence is removed too.
- The digit-group rule only knows the comma. "1.000" (German style) and "1 000"
  are not read as one thousand.
- ROUGE-L is the sentence-level F1 variant with equal weights. It does not do
  stemming or the summary-level union LCS, so its values will not match other
  ROUGE implementations exactly.
- `regex_match` treats `expected` as a pattern for every example in the run. A
  dataset that mixes plain references and patterns needs separate runs.
- The guard against slow patterns is a heuristic and there is no time limit on
  a match. See [`regex_match` and slow patterns](#regex_match-and-slow-patterns).
- Concurrency uses threads. That suits models that wait on the network; it
  does not speed up CPU-bound models.
- There is no retry, rate limiting or caching. `--resume` continues an
  interrupted run from `results.jsonl`, but it does not notice a dataset whose
  references changed in a way that should change the prompt: only the id and the
  input are compared.
- A truncated reply is flagged, not excluded. Its score still counts in the mean.
- Each example is a single prompt string. Multi-turn conversations and tool
  use are not supported.
- The confidence intervals cover the choice of examples only, not the variation
  between repeated runs of the same model. They are too narrow on very small
  datasets, and if every example has the same score the interval has zero width.
- `compare` does not test whether a delta is statistically significant.
- `compare` trusts the scores in the reports. If the two were written by
  versions that normalise text differently (see [CHANGELOG.md](CHANGELOG.md)), a
  change can come from the metric rather than the model. It warns about that,
  but it does not rescore anything itself.

## Roadmap

- Per-example metric selection in the dataset.
- Response caching keyed on model and prompt, so reruns do not repeat requests.
- A model-graded metric behind the same `Model` protocol.

## License

MIT. See [LICENSE](LICENSE).
