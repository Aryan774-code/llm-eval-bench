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
                                        |
                                        v
                                    report.py --> report.json, report.md
```

| Module | Responsibility |
| --- | --- |
| `dataset.py` | Loads and validates JSONL. Errors name the file and line. |
| `metrics.py` | `exact_match`, `token_f1`, `rouge_l`, `regex_match`, `contains`, and the registry. |
| `models.py` | The `Model` protocol and its three implementations. |
| `runner.py` | Runs examples concurrently, keeps dataset order, records errors per example. |
| `report.py` | Renders the run as JSON and Markdown. |
| `cli.py` | The `evalbench` command. |

### Dataset format

One JSON object per line. `expected` is a string or a list of acceptable
strings; with a list, each metric takes the best score over the references.
`id` is optional and defaults to the line number.

```json
{"id": "capital-france", "input": "What is the capital of France?", "expected": "Paris"}
{"id": "boiling-point", "input": "At what temperature in Celsius does water boil at sea level?", "expected": ["100", "100 degrees Celsius"]}
```

### Metrics

All metrics return a value between 0 and 1. The text metrics compare
normalised text: lowercased, punctuation removed, the articles "a", "an" and
"the" removed, whitespace collapsed.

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
from a real run on Windows with Python 3.14.

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --metrics exact_match,token_f1,rouge_l,contains
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean
-----------  -----
exact_match  0.375
token_f1     0.607
rouge_l      0.607
contains     0.625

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

`report.json` holds the same data in full: run details, aggregate scores, and
for every example the input, references, output, scores, latency and error.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset PATH` | required | JSONL dataset. |
| `--model SPEC` | required | `echo`, `rule:<rules.json>`, `anthropic` or `anthropic:<model id>`. |
| `--metrics LIST` | `exact_match,token_f1` | Comma-separated metric names. |
| `--concurrency N` | `4` | Worker threads. |
| `--limit N` | all | Only evaluate the first N examples. |
| `--out-dir DIR` | `reports` | Where `report.json` and `report.md` are written. |
| `--system TEXT` | none | System prompt, used by the anthropic model only. |

`evalbench metrics` lists the metric names.

Exit codes: `0` for a clean run, `1` if any example errored, `2` for bad
arguments or an invalid dataset.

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
write_reports(run, Path("reports"))
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite has 98 tests and runs offline in about a second. Metric values are
checked against hand-computed results, the runner is checked for ordering,
real parallelism and error capture, and the CLI is run against the shipped
sample dataset.

## Limitations

- All five metrics compare surface text. A correct answer phrased differently
  from the reference scores low, and a fluent wrong answer that reuses the
  reference's words scores high. There is no semantic or model-graded metric.
- Normalisation is English-centric (it removes "a", "an", "the") and splits on
  whitespace, so it is not suitable for languages without spaces between words.
- Punctuation is replaced by a space before comparison, so "3.14" becomes the
  two tokens "3" and "14".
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
- Aggregates are plain means with no confidence intervals. On small datasets a
  difference of a few points between runs may be noise.

## Roadmap

- Compare two `report.json` files and show which examples changed.
- Per-example metric selection in the dataset.
- A `--fail-under metric=value` flag for use in CI.
- Response caching keyed on model and prompt, so reruns do not repeat requests.
- Bootstrap confidence intervals for the aggregate scores.
- A model-graded metric behind the same `Model` protocol.

## License

MIT. See [LICENSE](LICENSE).
