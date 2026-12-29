# Troubleshooting

The errors a new user is most likely to meet, with the text the tool prints.
Every error message starts with `error:` and goes to stderr; the exit code is 2
unless noted.

## `evalbench: command not found`

The package is not installed in the Python environment that is active.
Activate the virtual environment (`source .venv/bin/activate`, on Windows
`.venv\Scripts\activate`) and run `pip install -e .` in the repository.
`python -m evalbench --version` works whenever the package is importable, even
if the `evalbench` script is not on the `PATH`.

## `pip install llm-eval-bench` installs something else, or nothing

This project is not on PyPI. Install from a clone, or download the wheel from
the [Releases page](https://github.com/Aryan774-code/llm-eval-bench/releases)
and install that file.

## `error: dataset not found: ...`

The path after `--dataset` does not exist. Paths are relative to the folder you
run the command in; the bundled examples need the repository root.

## `error: qa.jsonl:3: invalid JSON (...)`

Line 3 of the dataset is not one JSON object. The usual causes are a JSON array
or a pretty-printed object spread over several lines (the format is one object
per line), a trailing comma, or single quotes.

## `error: qa.jsonl:3: missing required field 'expected'`

Every line needs `input` (a string) and `expected` (a string or a non-empty
list of strings).

## `error: qa.jsonl:7: duplicate id '...'`

Two lines have the same `id`. Without an `id` the line number is used, so an
explicit `"id": "7"` can also collide with line 7.

## `error: qa.jsonl: not valid UTF-8 (...)`

Save the file as UTF-8. On Windows, files written by older tools are often in
a legacy code page or UTF-16.

## `error: unknown metric '...'`

`evalbench metrics` lists the names. Separate several with commas and no
spaces around them inside quotes: `--metrics exact_match,token_f1`.

## `error: qa.jsonl:4: example 'q4': regex_match: invalid regular expression ...`

With `--metrics regex_match`, every `expected` value is a regular expression.
A plain answer such as `C++` or `(a)` is then a broken or different pattern;
escape it (`C\+\+`) or use `exact_match` or `contains` for plain answers. In
JSON a backslash is written twice: `"expected": "\\b42\\b"`.

## `error: ... unsafe regular expression ...: a repeat inside a repeat ...`

The pattern has a shape that can take exponential time, such as `(a+)+` or
`(\w+\s?)*`. Rewrite it so that something required separates the rounds:
`(\w+\s)*\w+` in place of `(\w+\s?)*`.

## An example has the error `MetricError: regex_match gave up after 2 s`

One search hit the time limit. The pattern of that example backtracks too much
on the model's output; the check before the run cannot foresee every such
pattern. The example counts as 0 and the exit code is 1. Simplify the pattern.
If you are sure it is only slow, raise `--regex-timeout`, then run
`evalbench rescore` on the report (or the same command with `--resume`): the
saved output is scored again and the model is not called.

## An example has the error `MetricError: regex_match could not run with a time limit`

The helper process could not be started, which happens in frozen or embedded
Python builds without a usable interpreter path. `--regex-timeout 0` matches
in-process, without the limit.

## `error: ANTHROPIC_API_KEY is not set; it is required for the anthropic model`

Set the variable in your shell before the command. Nothing was sent.

## `error: the 'anthropic' package is not installed`

Run `pip install -e ".[anthropic]"` in the repository.

## Examples have errors such as `ModelError: Anthropic request failed: ...`

The request for that example failed: a rate limit, a network error or an
unknown model id. The run goes on and exits with code 1. Run the same command
with `--resume` to try only the failed examples again; there is no automatic
retry. A lower `--concurrency` helps with rate limits.

## `warning: 3 of 50 outputs were cut off at the token limit`

Those replies reached `--max-tokens`. They were scored as they are. Raise
`--max-tokens` and run again.

## `error: ...results.jsonl: cannot resume, it was written with model = ...`

`--resume` only continues a run with the same model, `--system` and
`--max-tokens`. Use the same settings, another `--out-dir`, or drop `--resume`
to start again (which replaces the file).

## `error: cannot write to --out-dir ...` or `cannot write ...: a folder with that name exists`

The output folder is checked before the model is called. Choose a folder you
can write to, and make sure nothing named `report.json`, `report.md` or
`results.jsonl` in it is a folder or read-only.

## `error: --out-dir is the folder of the report being rescored`

`rescore` never overwrites the report it reads. Leave `--out-dir` out (the new
report goes to a `rescored` folder beside the original) or name another folder.

## `error: --fail-under: metric '...' is not computed by this run`

A threshold needs its metric in `--metrics`.

## The exit code is 1 although the scores look fine

At least one example errored. The summary line says how many
(`Examples: 50 (2 errors)`); `report.md` shows `ERROR: ...` in the output column
of those rows.

## The scores differ from an older report of the same outputs

The scoring rules changed in 0.2.0 and again in 0.3.0; the
[changelog](../CHANGELOG.md) lists how. `evalbench compare` prints a note when
two reports come from different versions. Run `evalbench rescore` on the older
report and compare the result.

## Odd characters in the terminal on Windows

The reports are UTF-8 files and are not affected. Characters that the console
cannot show are replaced in the printed summary only. `compare --json` prints
ASCII-only JSON for the same reason.
