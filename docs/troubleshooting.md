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
JSON a backslash is written twice: `"expected": "\\b42\\b"`. `rescore` checks the
patterns in the report and names `report.json` instead of the dataset.

## `error: ... unsafe regular expression ...: a repeat inside a repeat ...`

The pattern has a shape that can take exponential time, such as `(a+)+` or
`(\w+\s?)*`. Rewrite it so that something required separates the rounds:
`(\w+\s)*\w+` in place of `(\w+\s?)*`.

## An example has the error `MetricError: regex_match gave up after 2 s`

One search hit the time limit. The pattern of that example backtracks too much
on the model's output; the check before the run cannot foresee every such
pattern. The example counts as 0 for `regex_match` and the exit code is 1. Simplify the pattern.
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

## Every anthropic example fails after `--base-url` or `ANTHROPIC_BASE_URL` was set

The address is used as it is, and the SDK adds `/v1/messages` to it. Give the
address of the server without that path, starting with `http://` or
`https://`. A 401 from a gateway usually means it reads the key from another
header than the one your SDK sends: current releases of the `anthropic` package
send `Authorization: Bearer <key>`, older ones `x-api-key: <key>`.

## Examples have the error `the input is too long for the command line of '...'`

The system limits how long the arguments of a program can be, and the question is
one of them. Set `"input": "stdin"` in the configuration if the program can read the
question from standard input. `run --resume` refuses the results saved before that
change, because they were made with another configuration.

## `error: ...: the program '...' was not found on PATH`

The first item of `argv` in a `command:` configuration is not an installed
program. Install it in the same environment as evalbench, or write its full
path. Nothing was run.

## `error: ...: '...' is the batch file ...`

On Windows, `cmd.exe` runs `.bat` and `.cmd` files and would read a question with
`&` or `|` in it as a command. Set `"input": "stdin"` if the program can read the
question from standard input. Otherwise start the program behind the batch file:
its `.exe`, or `python -m` and the module. Nothing was run.

## Examples have errors such as `ModelError: 'docuquery' exited with code 2: ...`

The program of a `command:` model failed for that example. The text after the
code is the end of what it printed to standard error. Run the same command by
hand with one question to see it whole. Other errors of this kind:
`did not finish within 60 s` (raise `timeout_seconds`), `is not valid JSON`
(the program printed something else than JSON, often a warning on standard
output), and `has no 'answer'` (the `json_path` is not in the output).

## `error: the llm_judge metric needs a judge` or `ANTHROPIC_API_KEY is not set; it is required for the llm_judge metric`

`llm_judge` asks Claude, so it needs `pip install -e ".[anthropic]"` and a key.
`--judge-dry-run` needs neither and shows what a run would send.

## Examples have errors such as `JudgeError: no valid verdict after two tries`

The judge's reply was not a verdict twice in a row, so the example has no
score; nothing is guessed. Other judge errors: `the judge budget of N calls is
used up` (run again with `--resume` and a larger `--judge-budget`; the model is
not called again and cached verdicts are free), `judge request failed` (the
request itself failed, for example at a gateway that rejects
`output_config`), and `the judge model declined to grade this example`.

## The `llm_judge` scores changed although nothing else did

They are not repeatable: see [the reference](reference.md#the-llm_judge-metric).
Verdicts in `--judge-cache` are reused, so a change means the cache was
deleted or moved, or the judge model, the rubric, the question, the answer or
a reference changed.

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
of those rows, and `-` for each score that is missing.

## The scores differ from an older report of the same outputs

The scoring rules changed in 0.2.0, in 0.3.0, (backticks only) in 0.4.0, in
0.5.0 (articles next to Markdown emphasis or hyphens, and failed metrics), in
0.6.0 (an "A" at the end of a line, contractions, a comma after a grouped number,
negative amounts), in 0.6.1 (negative amounts such as "-US$5" and "-€ 500",
raised numbers such as "10²") and in 0.6.2 (the label "A", percent signs, and
numbers next to "=", "~", "°" or the "$" of a formula); the [changelog](../CHANGELOG.md) lists how. `evalbench compare` prints a note when
two reports come from different versions. Run `evalbench rescore` on the older
report and compare the result.

## Odd characters in the terminal on Windows

The reports are UTF-8 files and are not affected. Characters that the console
cannot show are replaced in the printed summary only. `compare --json` prints
ASCII-only JSON for the same reason.
