# Using evalbench from another program

This page is the contract for programs that run `evalbench` or import it: the
command lines, the JSON they print, the exit codes and the one Python function.
What is written here does not change inside 0.6.x (see
[Stability](../README.md#stability)). The [reference](reference.md) describes
everything else.

- [The rules](#the-rules)
- [Exit codes](#exit-codes)
- [`evalbench run --json`](#evalbench-run---json) and [`rescore --json`](#evalbench-rescore---json)
- [`evalbench compare --json`](#evalbench-compare---json)
- [`evalbench metrics --json`](#evalbench-metrics---json)
- [The judge: `--judge-dry-run --json` and `calibrate --json`](#the-judge)
- [Being the caller: the `command` model](#being-the-caller-the-command-model)
- [From Python](#from-python)
- [Claude through another address](#claude-through-another-address)

## The rules

- With `--json`, standard output holds exactly one JSON object and nothing
  else. Progress, warnings, token usage and error messages go to standard
  error. Read the two streams separately.
- The JSON is ASCII (other characters are `\u` escapes) and indented. Parse it;
  do not match it line by line.
- Every object has `"schema_version": 1`. The number goes up when a key is
  removed or renamed or its meaning changes. Keys may be added without a new
  number, so ignore keys you do not know.
- When the exit code is 2 nothing is printed on standard output. The reason is
  one line on standard error that starts with `error:` (or argparse's
  `usage:` text for a mistyped option).
- With exit codes 0, 1 and 3 the JSON object is complete. `exit_code` inside it
  repeats the code of the process.
- Paths inside the JSON use forward slashes on every system.
- Nothing is read from standard input. Nothing prompts.

## Exit codes

| Code | Name | Meaning | JSON on stdout |
| --- | --- | --- | --- |
| `0` | success | Everything ran and every `--fail-under` threshold was met. | yes |
| `1` | partial result | The command finished, but at least one example has an `error`; its missing scores count as 0. For `calibrate`: at least one item got no verdict. | yes |
| `2` | bad usage or input error | A mistyped option, an unreadable or invalid file, a refused pattern, a missing program or key, a batch file as the program of a `command` model (see [below](#being-the-caller-the-command-model)), an unusable `--out-dir`. Nothing was sent to a model. | no |
| `3` | below threshold | A `--fail-under` threshold was missed, whether or not examples errored. | yes |
| `130` | interrupted | Ctrl-C during `run`. Finished examples are in `results.jsonl`; `run --resume` continues. | no |

`compare` and `metrics` only return 0 or 2.

## `evalbench run --json`

```bash
evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json \
    --limit 2 --group-by topic --fail-under exact_match=0.4 --out-dir reports/new --json
```

Real output of that command:

<!-- example: run -->
```json
{
  "schema_version": 1,
  "evalbench_version": "0.6.2",
  "model": "rule",
  "dataset": "examples/qa_sample.jsonl",
  "metrics": [
    "exact_match",
    "token_f1"
  ],
  "started_at": "2026-12-29T14:49:14+00:00",
  "duration_seconds": 0.0009,
  "concurrency": 4,
  "examples": 2,
  "errors": 0,
  "truncated": 0,
  "resumed": 0,
  "rescored_from": null,
  "usage": null,
  "aggregate": {
    "exact_match": 0.5,
    "token_f1": 0.6667
  },
  "confidence_intervals": {
    "method": "percentile bootstrap",
    "confidence": 0.95,
    "resamples": 1000,
    "seed": 0,
    "intervals": {
      "exact_match": {
        "low": 0.0,
        "high": 1.0
      },
      "token_f1": {
        "low": 0.3333,
        "high": 1.0
      }
    }
  },
  "group_by": "topic",
  "groups": {
    "geography": {
      "examples": 2,
      "errors": 0,
      "aggregate": {
        "exact_match": 0.5,
        "token_f1": 0.6667
      }
    }
  },
  "judge": null,
  "results": [
    {
      "id": "capital-france",
      "input": "What is the capital of France?",
      "expected": [
        "Paris"
      ],
      "output": "Paris",
      "scores": {
        "exact_match": 1.0,
        "token_f1": 1.0
      },
      "latency_seconds": 0.0002,
      "error": null,
      "truncated": false,
      "stop_reason": null,
      "usage": null,
      "metadata": {
        "topic": "geography"
      },
      "judge": null
    },
    {
      "id": "capital-japan",
      "input": "What is the capital of Japan?",
      "expected": [
        "Tokyo"
      ],
      "output": "The capital of Japan is Tokyo.",
      "scores": {
        "exact_match": 0.0,
        "token_f1": 0.33333333333333337
      },
      "latency_seconds": 0.0001,
      "error": null,
      "truncated": false,
      "stop_reason": null,
      "usage": null,
      "metadata": {
        "topic": "geography"
      },
      "judge": null
    }
  ],
  "command": "run",
  "exit_code": 0,
  "report_files": {
    "json": "reports/new/report.json",
    "markdown": "reports/new/report.md"
  },
  "thresholds": [
    {
      "metric": "exact_match",
      "minimum": 0.4,
      "value": 0.5,
      "passed": true
    }
  ]
}
```

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | `1`. |
| `evalbench_version` | string | The version that wrote this. |
| `model` | string | `echo`, `rule`, `anthropic:<model id>` or `command:<name>`. |
| `dataset` | string | The `--dataset` path as given. |
| `metrics` | list of strings | The metrics, in the order of `--metrics`. |
| `started_at` | string | ISO 8601, UTC. |
| `duration_seconds` | number | Wall-clock time of the run. |
| `concurrency` | integer | `--concurrency`. |
| `examples` | integer | Number of examples. |
| `errors` | integer | Examples with an `error`. Above 0 means exit code 1 (or 3). |
| `truncated` | integer | Examples whose output was cut off at the token limit. |
| `resumed` | integer | Results reused by `--resume`. |
| `rescored_from` | string or null | For `rescore`: the version that wrote the original report. |
| `usage` | object or null | `requests`, `input_tokens`, `output_tokens` summed over the examples, refused requests included; null if the model reports none. |
| `aggregate` | object | Metric name to mean score, 0 to 1, rounded to 4 places. A score that is missing because of an error counts as 0. |
| `confidence_intervals` | object or null | `method`, `confidence`, `resamples`, `seed`, and `intervals`: metric name to `{"low", "high"}`, or to null with a single example. |
| `group_by` | string or null | `--group-by`. |
| `groups` | object | Group name to `{"examples", "errors", "aggregate"}`. Empty without `--group-by`. |
| `judge` | object or null | Set when `llm_judge` ran. See [the judge](#the-judge). |
| `results` | list | One object per example, in dataset order. See below. |
| `command` | string | `run` or `rescore`. Not in `report.json`. |
| `exit_code` | integer | The exit code of the process. Not in `report.json`. |
| `report_files` | object | `json` and `markdown`: where the two reports were written. Not in `report.json`. |
| `thresholds` | list | One `{"metric", "minimum", "value", "passed"}` per `--fail-under`. Not in `report.json`. |

Each item of `results`:

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | string | The example's id. |
| `input` | string | The question. |
| `expected` | list of strings | The references. |
| `output` | string | What the model answered. Empty if the model failed. |
| `scores` | object | Metric name to score, 0 to 1, not rounded. A metric that failed is missing; empty if the model failed. |
| `latency_seconds` | number | Time for the model call and the scoring. |
| `error` | string or null | `<ErrorType>: <message>` if the model or a metric failed. Several failed metrics are separated by `; `. |
| `truncated` | boolean | True if the output was cut off at the token limit. |
| `stop_reason` | string or null | The model's stop reason, if it reports one. |
| `usage` | object or null | `input_tokens` and `output_tokens` of this example, also if the model refused. |
| `metadata` | object | The extra fields of the dataset line. |
| `judge` | object or null | The `llm_judge` verdict: `score` (1 to 5), `reasoning`, `cached`. |

The file `report.json` in `--out-dir` is the same object without `command`,
`exit_code`, `report_files` and `thresholds`. It is written with real
characters (UTF-8), not `\u` escapes.

## `evalbench rescore --json`

```bash
evalbench rescore reports/new/report.json --metrics contains --json
```

The same shape as `run --json`, with `"command": "rescore"` and
`rescored_from` set. No model is called. A refused `regex_match` pattern is exit
code 2, as for `run`.

## `evalbench compare --json`

```bash
evalbench compare reports/old/report.json reports/new/report.json --json
```

Real output:

<!-- example: compare -->
```json
{
  "schema_version": 1,
  "command": "compare",
  "old": {
    "evalbench_version": "0.6.2",
    "model": "echo",
    "dataset": "examples/qa_sample.jsonl",
    "metrics": [
      "exact_match",
      "token_f1"
    ],
    "examples": 2,
    "errors": 0
  },
  "new": {
    "evalbench_version": "0.6.2",
    "model": "rule",
    "dataset": "examples/qa_sample.jsonl",
    "metrics": [
      "exact_match",
      "token_f1"
    ],
    "examples": 2,
    "errors": 0
  },
  "warnings": [],
  "compared_examples": 2,
  "aggregate": {
    "exact_match": {
      "old": 0.0,
      "new": 0.5,
      "delta": 0.5
    },
    "token_f1": {
      "old": 0.0,
      "new": 0.666667,
      "delta": 0.666667
    }
  },
  "whole_reports": {
    "exact_match": {
      "old": 0.0,
      "new": 0.5
    },
    "token_f1": {
      "old": 0.0,
      "new": 0.666667
    }
  },
  "unchanged": 0,
  "improved": [
    {
      "id": "capital-france",
      "scores": {
        "exact_match": {
          "old": 0.0,
          "new": 1.0,
          "delta": 1.0
        },
        "token_f1": {
          "old": 0.0,
          "new": 1.0,
          "delta": 1.0
        }
      }
    },
    {
      "id": "capital-japan",
      "scores": {
        "token_f1": {
          "old": 0.0,
          "new": 0.333333,
          "delta": 0.333333
        }
      }
    }
  ],
  "regressed": [],
  "mixed": [],
  "errors_appeared": [],
  "errors_disappeared": [],
  "errors_in_both": [],
  "added": [],
  "removed": [],
  "redefined": []
}
```

| Key | Type | Meaning |
| --- | --- | --- |
| `schema_version`, `command` | | `1` and `compare`. |
| `old`, `new` | object | `evalbench_version`, `model`, `dataset`, `metrics`, `examples`, `errors` of each report. |
| `warnings` | list of strings | What could not be compared, in plain sentences. |
| `compared_examples` | integer | Examples with the same id, input and references in both reports. |
| `aggregate` | object | Metric name to `{"old", "new", "delta"}` over the compared examples. Values may be null. |
| `whole_reports` | object | Metric name to `{"old", "new"}` over each whole report. |
| `unchanged` | integer | Compared examples whose scores are all the same. |
| `improved`, `regressed`, `mixed` | list | `{"id", "scores"}` with the metrics that changed, each `{"old", "new", "delta"}`. |
| `errors_appeared`, `errors_disappeared`, `errors_in_both` | list | `{"id", "error"}` objects; `error` is the message of the newer report, or null. |
| `added`, `removed`, `redefined` | list | `{"id", "error"}` objects for examples only in the new report, only in the old one, or with another input or references. |

`compare` only reads the two files, so it exits with 0 or 2.

## `evalbench metrics --json`

<!-- example: metrics -->
```json
{
  "schema_version": 1,
  "command": "metrics",
  "metrics": [
    {
      "name": "exact_match",
      "needs_judge": false
    },
    {
      "name": "token_f1",
      "needs_judge": false
    },
    {
      "name": "rouge_l",
      "needs_judge": false
    },
    {
      "name": "regex_match",
      "needs_judge": false
    },
    {
      "name": "contains",
      "needs_judge": false
    },
    {
      "name": "llm_judge",
      "needs_judge": true
    }
  ]
}
```

## The judge

The `llm_judge` metric is off unless it is named in `--metrics`. It is
described in the [reference](reference.md#the-llm_judge-metric). The examples
below were captured with a local stand-in for the Messages API, not with a
real model; the two long strings are cut short here and marked with `…`.

When it ran, `run --json` and `report.json` carry a `judge` object and each
result a verdict:

<!-- example: judged -->
```json
{
  "judge": {
    "metric": "llm_judge",
    "model": "claude-opus-5-6",
    "prompt_version": "1",
    "rubric_version": "1",
    "rubric_sha256": "546f7b2a4e999201d9c3270c0db628d7c5dfcb24b202b01fca1434dc5c70e287",
    "system_prompt": "You are grading one answer to one question for an evaluation \u2026",
    "rubric": "5 - Correct and complete. The answer states what a reference \u2026",
    "scale": {
      "min": 1,
      "max": 5
    },
    "repeatable": false,
    "calls": 2,
    "cache_hits": 0,
    "failures": 0,
    "budget": 10,
    "usage": {
      "input_tokens": 22,
      "output_tokens": 14
    }
  },
  "results": [
    {
      "id": "capital-france",
      "scores": {
        "llm_judge": 1.0
      },
      "judge": {
        "score": 5,
        "reasoning": "States the capital named in the reference.",
        "cached": false
      }
    }
  ]
}
```

| Key of `judge` | Type | Meaning |
| --- | --- | --- |
| `metric` | string | `llm_judge`. |
| `model` | string | The judge model id. |
| `prompt_version` | string | Version of the judge's system prompt. |
| `rubric_version` | string | Version of the built-in rubric, or `custom` with `--judge-rubric`. |
| `rubric_sha256` | string | SHA-256 of the rubric text. |
| `system_prompt`, `rubric` | string | The full texts that were sent. |
| `scale` | object | `min` and `max` of the verdict: 1 and 5. The metric score is `(score - 1) / 4`. |
| `repeatable` | boolean | Always `false`: a judged score is not repeatable. |
| `calls` | integer | Requests sent to the judge in this run, retries included. |
| `cache_hits` | integer | Verdicts taken from the cache, without a request. |
| `failures` | integer | Examples that got no verdict. Each is an errored example. |
| `budget` | integer or null | `--judge-budget`. |
| `usage` | object | `input_tokens` and `output_tokens` of the judge's requests, those without a verdict included. |

### `--judge-dry-run --json`

On `run`, `rescore` and `calibrate`. Counts the judge requests, sends nothing,
writes nothing and needs no key.

```bash
evalbench run --dataset examples/qa_sample.jsonl --model rule:examples/rules.json --limit 2 \
    --metrics llm_judge --judge-budget 10 --judge-dry-run --json
```

<!-- example: dry-run -->
```json
{
  "schema_version": 1,
  "command": "run",
  "dry_run": true,
  "judge_model": "claude-opus-5-6",
  "examples": 2,
  "cached": 0,
  "calls": 2,
  "max_calls_with_retries": 4,
  "budget": 10,
  "within_budget": true
}
```

| Key | Type | Meaning |
| --- | --- | --- |
| `command` | string | `run`, `rescore` or `calibrate`. |
| `dry_run` | boolean | `true`. |
| `judge_model` | string | The model that would be asked. |
| `examples` | integer | Examples to judge. |
| `cached` | integer | Of those, how many already have a verdict in the cache. For `run` this is 0, because the answers do not exist yet, unless `--resume` finds saved ones. |
| `calls` | integer | Requests that will be sent if every reply is a valid verdict. |
| `max_calls_with_retries` | integer | `calls` times two: each request may be repeated once. |
| `budget` | integer or null | `--judge-budget`. |
| `within_budget` | boolean | True if the budget covers `max_calls_with_retries`, or there is none. |

### `evalbench calibrate --json`

```bash
evalbench calibrate --dataset cal.jsonl --json
```

<!-- example: calibrate -->
```json
{
  "schema_version": 1,
  "command": "calibrate",
  "dataset": "cal.jsonl",
  "items": 3,
  "judged": 3,
  "errors": 0,
  "exact_agreement": 0.6667,
  "within_one_agreement": 1.0,
  "mean_absolute_error": 0.3333,
  "weighted_kappa": 0.9412,
  "judge": {
    "metric": "llm_judge",
    "model": "claude-opus-5-6",
    "prompt_version": "1",
    "rubric_version": "1",
    "rubric_sha256": "546f7b2a4e999201d9c3270c0db628d7c5dfcb24b202b01fca1434dc5c70e287",
    "system_prompt": "You are grading one answer to one question for an evaluation \u2026",
    "rubric": "5 - Correct and complete. The answer states what a reference \u2026",
    "scale": {
      "min": 1,
      "max": 5
    },
    "repeatable": false,
    "calls": 3,
    "cache_hits": 0,
    "failures": 0,
    "budget": null,
    "usage": {
      "input_tokens": 33,
      "output_tokens": 21
    }
  },
  "results": [
    {
      "id": "right",
      "label": 5,
      "score": 5,
      "difference": 0,
      "reasoning": "States the capital named in the reference.",
      "cached": false,
      "error": null
    },
    {
      "id": "half",
      "label": 3,
      "score": 4,
      "difference": 1,
      "reasoning": "Two of the three colours; blue is missing.",
      "cached": false,
      "error": null
    },
    {
      "id": "wrong",
      "label": 1,
      "score": 1,
      "difference": 0,
      "reasoning": "The number is wrong.",
      "cached": false,
      "error": null
    }
  ],
  "exit_code": 0
}
```

| Key | Type | Meaning |
| --- | --- | --- |
| `dataset` | string | The set: a path, or `bundled:judge_calibration.jsonl`. |
| `items`, `judged`, `errors` | integer | Items in the set, items with a verdict, items without. |
| `exact_agreement` | number or null | Share of judged items where the verdict equals the label. |
| `within_one_agreement` | number or null | Share where it is at most one point away. |
| `mean_absolute_error` | number or null | Mean distance in points. |
| `weighted_kappa` | number or null | Cohen's kappa with quadratic weights. Null when there is nothing to compare it with. |
| `judge` | object | As above. |
| `results` | list | Per item: `id`, `label`, `score` (null on error), `difference` (score minus label), `reasoning`, `cached`, `error`. |
| `exit_code` | integer | 0, or 1 if `errors` is above 0. |

## Being the caller: the `command` model

evalbench can also be the program that runs another one. `--model
command:<file>` starts a command once per example and scores what it prints.
The file is JSON:

```json
{
  "name": "docuquery-ask",
  "argv": ["docuquery", "ask", "--index", ".docuquery/index.json", "--top-k", "4", "--json", "--", "{input}"],
  "input": "argument",
  "timeout_seconds": 60,
  "json_path": "answer"
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `argv` | required | The program and its arguments, as a list. It is started directly, never through a shell, so nothing in a question is expanded, split or run. On Windows a `.bat` or `.cmd` file always runs in `cmd.exe`, so it is refused (exit code 2) unless `input` is `"stdin"`. |
| `input` | `"argument"` | `"argument"`: the question replaces `{input}` wherever it stands in the arguments after the program; at least one must contain it. `"stdin"`: the question is written to the program's standard input as UTF-8 and no argument may contain `{input}`. |
| `timeout_seconds` | `60` | The program and the processes it started are ended after this long, and the example is an error. Ctrl-C ends them too. |
| `json_path` | none | Without it the answer is the whole standard output, stripped. With it the output must be JSON and the answer is the value at this dotted path (`answer`, `result.items.0.text`). A list of paths is tried in order and the first that exists is used. The value must be a string, a number, a boolean or a list of strings (joined with line breaks). |
| `name` | the file name | The model is reported as `command:<name>`. |
| `cwd` | the caller's | Folder to run the program in. A relative path is read from the folder of the configuration file. |
| `env` | none | Extra environment variables, as an object of strings. Their values are never written to a report or an error. |
| `ok_exit_codes` | `[0]` | Exit codes that count as success. |

An unknown key, a missing program, a refused batch file or a bad value stops `evalbench run` with
exit code 2 before anything is started. During the run, a non-zero exit code
(with the last 300 characters of the program's standard error), a timeout,
output that is not UTF-8, output that is not JSON, and a `json_path` that is
not there or leads to an object or null are each recorded as the `error` of
that example (`ModelError: ...`). The run goes on and ends with exit code 1.

Two configurations with datasets are in
[`examples/command/`](../examples/command/README.md).

## From Python

```python
from evalbench import evaluate

run = evaluate(
    "examples/qa_sample.jsonl",            # a path, or a list of evalbench.dataset.Example
    "rule:examples/rules.json",            # a --model value, or an object with name and generate()
    metrics=["exact_match", "token_f1"],
    out_dir="reports/from-python",         # optional: also write report.json and report.md
)
print(run.aggregate["exact_match"])        # 0.375
report = run.to_dict()                     # the report.json object described above
```

`evaluate(dataset, model, metrics=("exact_match", "token_f1"), *, concurrency=4,
limit=None, seed=0, group_by=None, out_dir=None, judge=None, system=None,
max_tokens=None, base_url=None)` returns an `evalbench.runner.RunResult`. It
raises `FileNotFoundError`, `evalbench.dataset.DatasetError`,
`evalbench.metrics.MetricError` or `evalbench.models.ModelError` where the
command line would exit with code 2. An example that fails does not raise: it
is in `run.results` with its `error`, and `run.errors` counts them.
`evalbench.SCHEMA_VERSION` is the number in `schema_version`.

## Claude through another address

`--model anthropic` and the `llm_judge` metric send Messages API requests
through the official `anthropic` SDK. Where they go is decided by, in order:

1. `--base-url URL` (on `run`, `rescore` and `calibrate`), or `base_url=` in Python;
2. the `ANTHROPIC_BASE_URL` environment variable;
3. the SDK's default.

The address must start with `http://` or `https://`. The key from
`ANTHROPIC_API_KEY` is sent to that one address and nowhere else. Current SDK
releases send it in the `Authorization: Bearer` header and older ones in
`x-api-key`, so a gateway in front of the API has to accept whichever your
installed SDK uses. The judge also sends `output_config.format` (structured
output); a gateway that rejects unknown request fields will fail every judge
request.
