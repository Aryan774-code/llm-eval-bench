# Tutorial: five minutes with the bundled files

This walk-through uses only files that ship in the repository, and no network.
Run the commands from the repository root after `pip install -e .`. The output
shown is real: a test runs every command on this page, in this order, and
compares what it prints.

## 1. Check the installation

```console
$ evalbench --version
evalbench 0.6.0
```

`python -m evalbench --version` does the same. If the command is not found, see
[troubleshooting](troubleshooting.md).

## 2. Run a model over a dataset

`examples/qa_sample.jsonl` holds eight questions, one JSON object per line:

```json
{"id": "capital-france", "input": "What is the capital of France?", "expected": "Paris", "topic": "geography"}
```

`examples/rules.json` is a stand-in for a model: a list of patterns and canned
answers, some of them deliberately wordy or wrong.

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --out-dir reports/rule
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
token_f1     0.607  [0.315, 0.875]

Wrote reports/rule/report.json
Wrote reports/rule/report.md
```

Three of eight answers equal their reference exactly (0.375). The interval
beside each mean is wide because eight examples say little.

Open `reports/rule/report.md` to see every example with its output and scores.
`reports/rule/report.json` holds the same in full, and
`reports/rule/results.jsonl` has one line per finished example, written while
the run was going.

## 3. More metrics, and scores per group

The dataset has a `topic` field. `--group-by` reports the means per topic:

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --out-dir reports/rule --metrics exact_match,token_f1,rouge_l,contains --group-by topic
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
token_f1     0.607  [0.315, 0.875]
rouge_l      0.607  [0.315, 0.875]
contains     0.625  [0.250, 1.000]

topic       examples  errors  exact_match  token_f1  rouge_l  contains
----------  --------  ------  -----------  --------  -------  --------
geography          2       0        0.500     0.667    0.667     1.000
maths              2       0        0.500     0.929    0.929     0.500
science            2       0        0.000     0.333    0.333     0.500
literature         1       0        1.000     1.000    1.000     1.000
language           1       0        0.000     0.000    0.000     0.000

Wrote reports/rule/report.json
Wrote reports/rule/report.md
```

`contains` is 1.000 for geography although `exact_match` is 0.500: "The capital
of Japan is Tokyo." is not equal to "Tokyo", but it contains it.

## 4. Compare two runs

Run a second "model". `echo` returns the question as its answer, so it scores
close to nothing:

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model echo --out-dir reports/echo --metrics exact_match,token_f1,rouge_l,contains
Model:    echo
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.000  [0.000, 0.000]
token_f1     0.018  [0.000, 0.054]
rouge_l      0.018  [0.000, 0.054]
contains     0.000  [0.000, 0.000]

Wrote reports/echo/report.json
Wrote reports/echo/report.md
```

`compare` matches the examples of two reports by id and lists what changed:

```console
$ evalbench compare reports/echo/report.json reports/rule/report.json
# Report comparison

|           | Old                      | New                      |
| --------- | ------------------------ | ------------------------ |
| evalbench | 0.6.0                    | 0.6.0                    |
| Model     | echo                     | rule                     |
| Dataset   | examples/qa_sample.jsonl | examples/qa_sample.jsonl |
| Examples  | 8                        | 8                        |
| Errors    | 0                        | 0                        |

## Aggregate scores

Mean over the examples compared (8). A score missing because of an error counts as 0.

| Metric      |   Old |   New |  Delta |
| ----------- | ----: | ----: | -----: |
| exact_match | 0.000 | 0.375 | +0.375 |
| token_f1    | 0.018 | 0.607 | +0.589 |
| rouge_l     | 0.018 | 0.607 | +0.589 |
| contains    | 0.000 | 0.625 | +0.625 |

## Examples

- Regressed: 0
- Improved: 6
- Mixed (better on one metric, worse on another): 0
- Unchanged: 2
- Errors that appeared: 0
- Errors that disappeared: 0
- Errors in both: 0
- Added: 0
- Removed: 0
- Same id, different input or references: 0

### Improved

| ID             | Metric      |   Old |   New |  Delta |
| -------------- | ----------- | ----: | ----: | -----: |
| capital-france | exact_match | 0.000 | 1.000 | +1.000 |
...
```

The output is Markdown, so it can be pasted into a pull request. `--json`
prints the same as JSON.

## 5. Score a report again, without a model

`rescore` reads the outputs stored in a report and scores them again. Use it to
add a metric to a run that was expensive, or after an upgrade that changed the
scoring rules:

```console
$ evalbench rescore reports/echo/report.json --metrics contains
Model:    echo
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric    mean   95% CI
--------  -----  --------------
contains  0.000  [0.000, 0.000]

Wrote reports/echo/rescored/report.json
Wrote reports/echo/rescored/report.md
```

The original report is left as it was.

## 6. Fail a CI job on a low score

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --out-dir reports/rule --fail-under exact_match=0.3 --fail-under token_f1=0.7
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
token_f1     0.607  [0.315, 0.875]

Wrote reports/rule/report.json
Wrote reports/rule/report.md

pass  exact_match 0.375 (minimum 0.3)
FAIL  token_f1 0.607143 (minimum 0.7)
```

The exit code of that command is 3, which fails a CI step. The reports are
written either way.

## 7. References that are patterns

With `--metrics regex_match`, `expected` is read as a regular expression and
searched in the raw output, ignoring case. `examples/regex_sample.jsonl` has
four such references, for example `^mars\.?$`:

```console
$ evalbench run --dataset examples/regex_sample.jsonl --model rule:examples/rules.json --out-dir reports/regex --metrics regex_match
Model:    rule
Dataset:  examples/regex_sample.jsonl
Examples: 4 (0 errors)

metric       mean   95% CI
-----------  -----  --------------
regex_match  0.750  [0.250, 1.000]

Wrote reports/regex/report.json
Wrote reports/regex/report.md
```

Three of the four patterns match; the rule file answers "Venus" for the Red
Planet. Every search has a time limit of two seconds (`--regex-timeout`), so a
pattern that backtracks without end costs one example, not the run.

## 8. Resume

Every finished example is in `results.jsonl`. If a run is interrupted with
Ctrl-C (exit code 130) or killed, the same command with `--resume` only calls
the model for what is missing. Here nothing is missing, so all eight results
are reused:

```console
$ evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --out-dir reports/rule --resume
Model:    rule
Dataset:  examples/qa_sample.jsonl
Examples: 8 (0 errors)
Resumed:  8 results reused from an earlier run

metric       mean   95% CI
-----------  -----  --------------
exact_match  0.375  [0.125, 0.750]
token_f1     0.607  [0.315, 0.875]

Wrote reports/rule/report.json
Wrote reports/rule/report.md
```

## Where next

- Your own dataset: one JSON object per line with `input` and `expected`; see
  the [reference](reference.md#dataset-format).
- A real model: `--model anthropic` with `ANTHROPIC_API_KEY` set, after
  `pip install -e ".[anthropic]"`. Every example is a billed request, so start
  with `--limit 2`.
- Everything else: [reference](reference.md) and
  [troubleshooting](troubleshooting.md).
