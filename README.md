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
                                    report.py --> report.json, report.md
                                                      |
                  another report.json ----------->  compare.py --> what changed
```

| Module | Responsibility |
| --- | --- |
| `dataset.py` | Loads and validates JSONL. Errors name the file and line. |
| `metrics.py` | `exact_match`, `token_f1`, `rouge_l`, `regex_match`, `contains`, and the registry. |
| `models.py` | The `Model` protocol and its three implementations. |
| `runner.py` | Runs examples concurrently, keeps dataset order, records errors per example. |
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
lines and a leading byte order mark are ignored.

```json
{"id": "capital-france", "input": "What is the capital of France?", "expected": "Paris"}
{"id": "boiling-point", "input": "At what temperature in Celsius does water boil at sea level?", "expected": ["100", "100 degrees Celsius"]}
```

### Metrics

All metrics return a value between 0 and 1. The text metrics compare
normalised text: lowercased, punctuation removed, the articles "a", "an" and
"the" removed, whitespace collapsed. Composed and decomposed accents compare
equal. Two exceptions stop wrong answers from comparing equal:

- The minus sign of a negative number is kept, so "-5" does not match "5".
- A reference that consists only of articles or punctuation, such as the
  multiple-choice answer "A" or the operator "%", is compared with them kept.
  Otherwise nothing of it would be left and an empty output would match.

| Name | Meaning |
| --- | --- |
| `exact_match` | 1 if the normalised output equals the normalised reference. |
| `contains` | 1 if the reference appears in the output as a run of whole tokens. |
| `regex_match` | 1 if `expected`, read as a regular expression, matches the raw output (case-insensitive). |
| `token_f1` | Harmonic mean of token precision and recall. Order is ignored; repeated tokens are counted as a multiset. |
| `rouge_l` | F1 over the longest common subsequence of tokens, so order matters. Precision and recall are weighted equally. |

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
`run_eval` from Python.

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

`report.json` holds the same data in full: run details, aggregate scores with
their confidence intervals, and for every example the input, references, output,
scores, latency and error.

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

### Comparing two runs

`evalbench compare OLD NEW` takes two `report.json` files. Here two answers in
the rule file were edited between the runs: "The capital of Japan is Tokyo."
became "Tokyo", and "Jane Austen" became "Emily Bronte". The mean exact match is
the same in both runs, but two examples changed.

```console
$ evalbench compare reports/old/report.json reports/new/report.json
# Report comparison

|          | Old                      | New                      |
| -------- | ------------------------ | ------------------------ |
| Model    | rule                     | rule                     |
| Dataset  | examples/qa_sample.jsonl | examples/qa_sample.jsonl |
| Examples | 8                        | 8                        |
| Errors   | 0                        | 0                        |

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
| `--out-dir DIR` | `reports` | Where `report.json` and `report.md` are written. |
| `--system TEXT` | none | System prompt, used by the anthropic model only. |
| `--fail-under METRIC=VALUE` | none | Exit with code 3 if the mean of the metric is below the value. Repeatable. |
| `--seed N` | `0` | Seed for the confidence intervals. It is not passed to the model. |

`evalbench metrics` lists the metric names.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | Clean run, all thresholds met. |
| `1` | At least one example errored; any thresholds were still met. |
| `2` | Bad arguments, an unreadable or invalid input file, or an unusable `--out-dir`. |
| `3` | A `--fail-under` threshold was missed, whether or not examples errored. |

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
  stderr at the end of the run.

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

The suite has 219 tests and runs offline in about a second. Metric values are
checked against hand-computed results, the runner is checked for ordering,
real parallelism and error capture, and the CLI is run against the shipped
sample dataset. `compare` is also tested on a report written by version 0.1.0.

## Limitations

- All five metrics compare surface text. A correct answer phrased differently
  from the reference scores low, and a fluent wrong answer that reuses the
  reference's words scores high. There is no semantic or model-graded metric.
- Normalisation is English-centric (it removes "a", "an", "the") and splits on
  whitespace, so it is not suitable for languages without spaces between words.
- Punctuation is replaced by a space before comparison, so "3.14" becomes the
  two tokens "3" and "14". It gets half credit against "3.15" on token F1,
  `contains` finds "3" in it, and ".5" equals "5" on exact match.
- A hyphen directly before a digit counts as a minus sign unless a letter, digit
  or closing bracket precedes it. "pages 3 -5" is therefore read as minus five.
- ROUGE-L is the sentence-level F1 variant with equal weights. It does not do
  stemming or the summary-level union LCS, so its values will not match other
  ROUGE implementations exactly.
- `regex_match` treats `expected` as a pattern for every example in the run. A
  dataset that mixes plain references and patterns needs separate runs.
- Concurrency uses threads. That suits models that wait on the network; it
  does not speed up CPU-bound models.
- There is no retry, rate limiting, caching or resume. An interrupted run
  starts again from the first example.
- Each example is a single prompt string. Multi-turn conversations and tool
  use are not supported.
- The confidence intervals cover the choice of examples only, not the variation
  between repeated runs of the same model. They are too narrow on very small
  datasets, and if every example has the same score the interval has zero width.
- `compare` does not test whether a delta is statistically significant.
- `compare` trusts the scores in the reports. If the two were written by
  versions that normalise text differently (see [CHANGELOG.md](CHANGELOG.md)), a
  change can come from the metric rather than the model.

## Roadmap

- Per-example metric selection in the dataset.
- Response caching keyed on model and prompt, so reruns do not repeat requests.
- A model-graded metric behind the same `Model` protocol.

## License

MIT. See [LICENSE](LICENSE).
