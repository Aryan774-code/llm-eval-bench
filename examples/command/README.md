# Evaluating another program with the `command` model

Each file here is a configuration for `--model command:<file>` with a small
dataset. evalbench starts the program once per example, without a shell, and
scores what it prints. See [the reference](../../docs/reference.md#the-command-model)
for every key.

These configurations are tested with stand-in programs only, not with the real
tools. If a tool's options or JSON fields differ from what is written here,
change `argv` or `json_path`.

## docuquery

`docuquery_ask.json` asks [docuquery-rag](https://github.com/Aryan774-code/docuquery-rag)
each question and reads the `answer` field of `docuquery ask --json`. It
expects an index at `.docuquery/index.json` in the folder you run from, so
build one first:

```bash
docuquery index path/to/your/documents
evalbench run --dataset examples/command/docuquery_questions.jsonl \
    --model command:examples/command/docuquery_ask.json --metrics contains,token_f1
```

The four questions in `docuquery_questions.jsonl` are about docuquery's own
sample documents. Replace them with questions about yours. The extractive
answerer quotes sentences, so `contains` is the metric that fits: it asks
whether the expected words appear in the answer.

## mini-agent

`mini_agent.json` gives each task to
[mini-agent](https://github.com/Aryan774-code/mini-agent) in its JSON mode
with the offline scripted model, and reads the final answer from the first of
the fields `final_answer`, `answer` or `output` that is there. Point
`--script` and `--sandbox` in `argv` at your own files; relative paths are
read from the folder you run from.

```bash
evalbench run --dataset examples/command/mini_agent_tasks.jsonl \
    --model command:examples/command/mini_agent.json --metrics contains --concurrency 1
```

The scripted model replays one script whatever the task is, so this shows the
plumbing, not the agent's ability. Use `--model anthropic` in `argv` to
evaluate a real agent; every example is then at least one billed request.
