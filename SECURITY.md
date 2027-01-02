# Security

## Reporting a problem

Please report security problems privately, not in a public issue. On the
repository page, open the **Security** tab and choose **Report a
vulnerability** (GitHub's private vulnerability reporting):
<https://github.com/Aryan774-code/llm-eval-bench/security/advisories/new>

Say what you did, what happened and what you expected, with the smallest
dataset or command that shows it. This is a personal project maintained in
spare time, so there is no guaranteed response time. Fixes go into the next
release and are noted in the changelog. Only the latest release is maintained.

## What the tool does

`evalbench` reads a dataset file, a rules file or report files that you name,
sends each `input` to the model you chose, and writes three files into the
output folder you chose. It has no server, opens no port and stores no
credentials. The only network traffic is the anthropic model's requests, made
by the official SDK when you select that model.

## What it protects against

- **A regular expression that never finishes.** With `regex_match`, patterns
  come from the dataset. Each search runs in a helper process and is killed
  after `--regex-timeout` seconds (default 2), and the common exponential
  shapes are refused before the run. `--regex-timeout 0` removes that
  protection.
- **Malformed input files.** A dataset, rules file, report or `results.jsonl`
  that is not valid is reported as an error with exit code 2. Property-based
  tests check that arbitrary bytes in a dataset never cause anything else.
- **Losing a report.** Reports are written to a temporary file and moved into
  place, the output folder is checked before any model call, and `rescore`
  refuses to overwrite the report it reads.
- **The API key leaking into files.** The key is read from
  `ANTHROPIC_API_KEY`, passed to the SDK, and never written to a report, to
  `results.jsonl`, to the judge's cache or to the terminal. It is sent to one
  address: `--base-url`, else `ANTHROPIC_BASE_URL`, else the SDK's default.
  Tests check both with the real SDK against a local stub.
- **Shell injection through a dataset.** The `command` model starts its
  program with an argument list and no shell, so a question is one argument
  whatever it contains. On Windows a `.bat` or `.cmd` file always runs in
  `cmd.exe`, which reads its arguments as a command line. Up to 0.6.0 a question
  could run a command that way. Such a program is now refused unless the question
  goes to its standard input. A program that is itself a shell (`sh -c`,
  `cmd /c`) is your choice and is not refused.
- **Instructions hidden in an answer that is being judged.** The `llm_judge`
  metric sends the question, the references and the answer as one JSON object
  and tells the judge that they are data. This lowers the risk; it does not
  remove it, and a judged score is an opinion of a model, not a measurement.
- **Table injection in `report.md`.** Pipes and line breaks in inputs, outputs
  and names are escaped or flattened so that a cell cannot break the table.

## What it does not protect against

- **The content of a dataset.** Every `input` is sent to the model as it is.
  With the anthropic model that means it leaves your machine and is billed. Do
  not run a dataset you have not read. Nothing limits the number of requests
  except `--limit`.
- **The content of model outputs.** Outputs are copied into `report.json` and
  `report.md` without filtering. `report.md` escapes table syntax only: other
  Markdown or HTML in an output is kept, so a viewer that renders HTML will
  render it. Outputs printed in a terminal are not printed by this tool, but if
  you `cat` a report, any terminal escape sequences in it reach your terminal.
- **Command configurations.** `command:<file>` runs the program the file
  names, with your permissions, once per example, and gives it every `input`
  of the dataset. Only use configurations you wrote or read. The values of its
  `env` key are not written to reports or errors, but the file itself is plain
  text: do not put a key in it. The end of the program's standard error is
  copied into the report when it fails.
- **Where the base URL points.** `--base-url` and `ANTHROPIC_BASE_URL` are
  used as given, `http://` included. Whoever runs that address receives your
  key and every input.
- **What the judge is sent.** With `llm_judge`, every question, reference and
  model output leaves your machine and is billed, one request per example.
  `--judge-budget` caps the requests and `--judge-dry-run` counts them.
- **Rules files.** `rule:<file>` compiles the file's patterns without the
  checks and without the time limit that `regex_match` has. Only use rules
  files you wrote or read.
- **Memory.** The dataset and all results are held in memory, and a single very
  large line is read whole. There is no size limit.
- **Paths.** `--dataset`, `--out-dir` and the report arguments are used as
  given, with your permissions. `--out-dir` will replace files named
  `report.json`, `report.md` and `results.jsonl` in that folder.
- **Private data in reports.** Reports hold every input and output in full.
  Treat them like the dataset.
