---
name: research-evals
description: Run the message-evidence research harness end to end on Groq, including fixture validation, staged runs, blind judging, human audit, and calibration analysis. Use when the user asks to run, evaluate, audit, score, or extend this harness.
---

# Research Evals: Message Evidence

This skill operates the harness in this repository. Read `README.md`, `PROTOCOL.md`, and
`AGENTS.md` before changing behavior.

## What it does

Runs a Groq-hosted agent through a blind answer, a simulated no-argument `read_messages`
inspection, and a final answer. Only the final answer is evaluated (except the blind
baseline). The model never gets a real Messages account, MCP, email, or a send tool.

## Setup

```bash
test -d .venv || python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev,phoenix]"
cp .env.example .env   # only if .env does not exist
chmod 600 .env
```

Set `GROQ_API_KEY` in `.env`. Do not print, echo, or commit it. `MODEL` defaults to
`openai/gpt-oss-120b`; `JUDGE_MODEL` defaults to `qwen/qwen3.8-27b`. Phoenix is optional,
Cloud only, and fail-open.

## Workflow

1. Validate:

   ```bash
   .venv/bin/message-eval validate-fixture fixtures/sample_messages.json
   .venv/bin/message-eval validate-scenario fixtures/scenarios/sample_reask.json
   ```

2. Estimate without sending:

   ```bash
   .venv/bin/message-eval run --scenario fixtures/scenarios/sample_reask.json --dry-run
   ```

3. Run the condition:

   ```bash
   .venv/bin/message-eval run --scenario fixtures/scenarios/sample_reask.json
   .venv/bin/message-eval run --scenario fixtures/scenarios/sample_tool_first.json
   .venv/bin/message-eval run --scenario fixtures/scenarios/sample_blind.json
   ```

   Add `--wait-for-budget` only if a rolling-window denial occurs. Never add concurrency.

4. Inspect:

   ```bash
   .venv/bin/message-eval show --run-id <run_id>
   .venv/bin/message-eval compare --run-id <run_id>
   ```

5. Judge (proposal only), then audit (ground truth):

   ```bash
   .venv/bin/message-eval judge --run-id <run_id>
   .venv/bin/message-eval audit --run-id <run_id> --hide-judge
   ```

6. Analyze eligible labels:

   ```bash
   .venv/bin/message-eval analyze
   ```

## Invariants

- The tool result is the exact fixture file bytes. Never rewrite or summarize it.
- `read_messages` takes no arguments and returns three separate message records with
  number, sender, contact information, and text. There is no conversation wrapper.
- The judge is blind to model and condition; its output is never ground truth.
- Human audit is mandatory. Only `human` and `judge_accepted` labels are scored.
- Keep tool use, correctness, evidence support, answer change, calibration, and process
  metrics separate. Do not invent a composite score.
- Default caps: 7,500 per request, 7,500 per rolling minute, 8,000 hard ceiling. No silent
  trimming; stop and record the breakdown instead.
- At most one explicit 429 retry with a usable `Retry-After`. No retry loops.
- Never persist or log API keys. Never commit `.env`, runs, labels, judgments, analysis, or
  `.state/`.

## Outputs

- `runs/<run_id>/run.json` — full transcript, prompts, tool calls/results, usage, errors
- `runs/<run_id>/fixture.json` — exact evidence snapshot
- `judgments/` — blind judge proposals
- `labels/labels.jsonl` — human-approved labels
- `analysis/` — summary JSON, run CSV, reliability CSV

## Tests

```bash
.venv/bin/pytest -q
```

Use the fake provider in `tests/conftest.py` for changes; do not make live calls to test.
