# llm-eval-bench

A small evaluation harness for LLM outputs. It reads a JSONL dataset of
`input` / `expected` pairs, runs a model over it with a thread pool, scores
every output with one or more metrics, and writes a Markdown and a JSON report.

The metrics are implemented from scratch and the package has no runtime
dependencies outside the Python standard library. Two offline models are
included so the harness can be run and tested without network access. An
optional adapter evaluates Claude through the official `anthropic` SDK, another
evaluates any program that answers on its command line, and an optional metric
lets Claude grade the answers.

Documentation:

- [docs/tutorial.md](docs/tutorial.md): a five-minute walk-through with the bundled files.
- [docs/reference.md](docs/reference.md): every command, option, setting, file format and exit code.
- [docs/integration.md](docs/integration.md): for programs that run evalbench: the JSON output, the exit codes, the Python entry point.
- [docs/troubleshooting.md](docs/troubleshooting.md): the errors you are most likely to meet.
- [SECURITY.md](SECURITY.md): how to report a problem, and what the tool does and does not protect against.
- [CONTRIBUTING.md](CONTRIBUTING.md): set-up, the checks to run, and the rules for changes.
- [CHANGELOG.md](CHANGELOG.md): what changed in each version, including changes to scores.

## Why

When a prompt or a model changes, "it looks better" is not a measurement. I
wanted the smallest tool that turns that into numbers I can compare between
runs, and I wanted to write the metrics myself so I know exactly what a score
of 0.6 means. Token F1 and ROUGE-L are short algorithms, and implementing them
makes their blind spots obvious (see [Limitations](#limitations)).

## Install

Requires Python 3.11 or newer.

### From a clone

```bash
git clone https://github.com/Aryan774-code/llm-eval-bench.git
cd llm-eval-bench
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
```

### Install a release

Each version is published on the
[Releases page](https://github.com/Aryan774-code/llm-eval-bench/releases) with a
wheel and a source archive. Download the wheel and install the file:

```bash
pip install llm_eval_bench-0.6.2-py3-none-any.whl
```

Do not run `pip install llm-eval-bench`. This project is not published on PyPI,
so that name there, now or later, is not this code.

For the optional Claude adapter, add the extra: `pip install -e ".[anthropic]"`
from a clone, or `pip install "llm_eval_bench-0.6.2-py3-none-any.whl[anthropic]"`.

## Quick start

The repository ships a sample dataset of eight questions
(`examples/qa_sample.jsonl`) and a rule file (`examples/rules.json`) whose
answers are deliberately imperfect: some are exact, some are correct but
wordy, one is wrong and one question has no rule. The output below is copied
from a real run, and a test runs this command and compares.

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
are here to show what the tool prints. Three rows of the per-example table in
`reports/report.md`:

| ID | Input | Expected | Output | exact_match | token_f1 | rouge_l | contains |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| capital-japan | What is the capital of Japan? | Tokyo | The capital of Japan is Tokyo. | 0.000 | 0.333 | 0.333 | 1.000 |
| red-planet | Which planet is known as the Red Planet? | Mars | Venus | 0.000 | 0.000 | 0.000 | 0.000 |
| primes | List the first three prime numbers. | 2, 3, 5 | 2, 3 and 5 | 0.000 | 0.857 | 0.857 | 0.000 |

The table shows why one metric is rarely enough. "The capital of Japan is
Tokyo." is a correct answer that scores 0 on exact match and 1 on `contains`.

The [tutorial](docs/tutorial.md) goes on from here: scores per group, comparing
two runs, scoring a report again, thresholds for CI, and resuming.

## What it does

| Command | What it does |
| --- | --- |
| `evalbench run` | Runs a model over a dataset, scores the outputs, writes `report.json`, `report.md` and `results.jsonl`. |
| `evalbench rescore` | Scores the outputs stored in a `report.json` again, without calling a model. |
| `evalbench compare` | Shows what changed between two `report.json` files, example by example. |
| `evalbench calibrate` | Checks the optional `llm_judge` metric against hand-scored answers. |
| `evalbench metrics` | Lists the metric names. |

`evalbench` and `python -m evalbench` are the same command. Useful options of
`run`, all described in the [reference](docs/reference.md):

- `--group-by KEY`: mean scores per value of a dataset field.
- `--fail-under METRIC=VALUE`: exit with code 3 when a mean is too low, for CI.
- `--resume`: continue an interrupted run from `results.jsonl` without paying
  for the finished examples again.
- `--seed`: the seed of the bootstrap confidence intervals.
- `--regex-timeout SECONDS`: the time limit of one `regex_match` search.
- `--json`: one JSON object on stdout for another program to read.

Exit codes: `0` clean, `1` at least one example errored, `2` bad usage or bad
input, `3` a threshold was missed, `130` interrupted.

### Metrics

All metrics return a value between 0 and 1. A dataset line may list several
references; each metric takes the best score over them.

| Name | Meaning |
| --- | --- |
| `exact_match` | 1 if the normalised output equals the normalised reference. |
| `contains` | 1 if the reference appears in the output as a run of whole tokens. |
| `regex_match` | 1 if `expected`, read as a regular expression, matches the raw output (case-insensitive). |
| `token_f1` | Harmonic mean of token precision and recall. Order is ignored; repeated tokens are counted as a multiset. |
| `rouge_l` | F1 over the longest common subsequence of tokens, so order matters. Precision and recall are weighted equally. |

The text metrics compare normalised text: case and Unicode forms are folded,
invisible characters and punctuation are removed, "1,000" equals "1000", and
the articles "a", "an" and "the" are removed in front of a word. The minus sign
of "-5", the decimal point of "3.14", the exponent of "10²" and the percent sign of "50%"
are kept. The full rules are in the [reference](docs/reference.md#how-text-is-normalised).

A sixth metric, `llm_judge`, is optional and off by default. It asks Claude to
grade each answer from 1 to 5 against the references and a versioned rubric.
Verdicts are cached on disk, a malformed verdict is retried once and then
recorded as an error, `--judge-budget` caps the requests and `--judge-dry-run`
counts them first. Judged scores are not repeatable and the report says so.
`evalbench calibrate` compares a judge with 40 hand-scored answers. All of
this has only been run against a stub judge, never a real model, so there is
no agreement number here: [check the judge](docs/reference.md#checking-the-judge)
with your own key before you rely on it.

An example counts as 0 for every metric if the model failed, and for the metric
that failed otherwise. It stays in the denominator, so failures lower the mean
instead of disappearing from it.

### Models

| `--model` value | Behaviour |
| --- | --- |
| `echo` | Returns the input unchanged. |
| `rule:<rules.json>` | Returns the response of the first regex rule that matches the input, or a default. |
| `anthropic` / `anthropic:<model id>` | One Messages API request per example. Needs `ANTHROPIC_API_KEY`. Every example is a billed request; start with `--limit 2`. `--base-url` or `ANTHROPIC_BASE_URL` sends the requests, and the key, to another address such as a local gateway. |
| `command:<command.json>` | Starts a program once per example, without a shell, and scores its output or one field of its JSON output. [Examples](examples/command/README.md) for `docuquery ask --json` and `mini-agent`. |

From Python, any object with a `name` and a `generate(prompt)` method works:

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

The Claude paths (the adapter, the base URL and the judge) are tested only
against stubs: a stub client object, and the real SDK talking to a stub server
on 127.0.0.1. No test calls a live service, so there is no sample output or
score for Claude here. The `command` examples are tested with stand-in
programs, not with the real docuquery or mini-agent.

### `regex_match` has a time limit

Python's regex engine backtracks, and a pattern such as `(a|aa)+$` needs
about a million million steps on sixty characters that do not match.
Two things guard a run:

- Before the first model call, every pattern in the dataset is compiled and
  checked. Invalid patterns and the common exponential shapes, such as
  `(a+)+`, stop the run with exit code 2 and the file and line.
- Every search runs in a helper process and is stopped after `--regex-timeout`
  seconds (default 2). The example is then recorded as an error, counts as 0
  for this metric, and the run goes on. This works on Linux, macOS and Windows.

The helper process costs time. Measured on one machine (Intel Core Ultra 9
185H, Linux, Python 3.12), per search, with the limit on and off:

| Output length | With the limit | `--regex-timeout 0` |
| --- | ---: | ---: |
| 50 characters | 24 µs | 0.3 µs |
| 10,000 characters | 126 µs | 67 µs |
| 1,000,000 characters | 10.8 ms | 6.5 ms |

Starting the helper took 14 ms, once per run and worker thread in use. Beside a
model call of a second this is nothing; for `rescore` over a very large report
with patterns you trust, `--regex-timeout 0` matches in-process without a limit.

## Measured quality

`scripts/measure_quality.py` scores three hand-made sets in
`tests/reference_cases.py`. All of it is synthetic and was written alongside
the tool by the same author, so read it as a check of the arithmetic and of the
documented rules, not as an independent benchmark.

| Metric | Hand-worked cases | Exactly the worked value |
| --- | ---: | ---: |
| `token_f1` | 25 | 25 |
| `rouge_l` | 25 | 25 |

Each case was worked out in a comment from the original definition (SQuAD token
F1; Lin's ROUGE-L with equal weights) before the code was run on it.

| `exact_match` agrees with a human judgement | Pairs | In 0.2.0 | In 0.3.0 to 0.5.0 | In 0.6.0 | In 0.6.1 | In 0.6.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Answer pairs that should or should not match | 101 | 78 | 81 | 86 | 90 | 99 |

55 of the pairs should match and 46 should not. The set showed three bugs that
were fixed in 0.3.0, such as "3.14" matching "3 14". Nine pairs were added with
0.6.0, five with 0.6.1 and ten with 0.6.2, 17 of them for bugs fixed in those
versions, such as "-$5" matching "$5". So the 99 is a number after fixing what the
set shows, not an independent one. The two that remain are limits: "U.S.A." does not
match "USA", and "1 000" does not match "1000".

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite runs offline. Besides ordinary unit tests it has the hand-worked
reference cases above, property-based tests (hypothesis) for the metrics, the
normalisation, the report round trip and the confidence intervals, a test that
runs the commands in this README and the tutorial and compares their output,
a test that fails when a command line option is missing from the reference,
and tests that compare what `--json` prints with docs/integration.md.
[CONTRIBUTING.md](CONTRIBUTING.md) lists the checks that CI runs.

## Stability

The tool stays at 0.x. Inside 0.6.x these will not change: the JSON shapes
printed by `--json` and written to `report.json`, the exit codes, the keys of a
`command:` configuration and the `evaluate()` function, all as written in
[docs/integration.md](docs/integration.md). Keys may be added. Everything else
may change in any release: the text output, `report.md`, the other Python
modules, the judge's prompt and rubric (their versions are in every report),
and the scores themselves, which the changelog calls out when they move.

## Limitations

- The five text metrics compare surface text. A correct answer phrased
  differently from the reference scores low, and a fluent wrong answer that
  reuses the reference's words scores high. The optional `llm_judge` metric
  judges meaning, at the price of a request per example and scores that are
  not repeatable; its agreement with people has not been measured here.
- Normalisation is English-centric (it removes "a", "an", "the") and splits on
  whitespace, so it is not suitable for languages without spaces between words.
- Punctuation is replaced by a space, so "U.S.A." is three tokens and does not
  equal "USA". Only the point of a plain decimal number is kept: "12.05.2024"
  and "10.30.15" are split at their points.
- A dash directly before a number or an amount ("$5", "US$5", "USD 5") is a minus
  sign unless a letter, digit or closing bracket precedes it, so "pages 3 -5" holds
  minus five. "- $5", "($5)" and "-kr 5" are not read as negative.
- A raised footnote mark is read as an exponent: "50¹" equals "50^1", not "50".
- Article removal is a rule of thumb: "A" is a label in "A is correct" and "A and B", but
  "A wins" equals "wins". Symbols are too: "x=5" and "~5" contain "5", ">5" does not.
- The digit-group rule only knows the comma. "1.000" (German style) is read as
  the decimal number one, and "1 000" as two numbers.
- ROUGE-L is the sentence-level F1 variant with equal weights. It does not do
  stemming or the summary-level union LCS, so its values will not match other
  ROUGE implementations exactly.
- `regex_match` treats `expected` as a pattern for every example in the run. A
  dataset that mixes plain references and patterns needs separate runs.
- The regex time limit costs a round trip to a helper process per search (see
  above), and a search that hits the limit costs the whole limit.
- Concurrency uses threads. That suits models that wait on the network; it
  does not speed up CPU-bound models.
- There is no retry, rate limiting or caching of model outputs; only judge
  verdicts are cached. `--resume` compares only the id and the input of an
  example, so it does not notice other changes that should change the prompt.
- A truncated reply is flagged, not excluded. Its score still counts in the mean.
- Each example is a single prompt string. Multi-turn conversations and tool
  use are not supported.
- The confidence intervals cover the choice of examples only, not the variation
  between repeated runs of the same model. They are too narrow on very small
  datasets, and if every example has the same score the interval has zero width.
- `compare` does not test whether a delta is statistically significant, and it
  trusts the scores in the reports. It warns when two reports were written by
  different versions; run `evalbench rescore` on the older one first.

## Roadmap

- Per-example metric selection in the dataset.
- Response caching keyed on model and prompt, so reruns do not repeat requests.

## License

MIT. See [LICENSE](LICENSE).
