# AGENTS.md

Rules for coding agents working in this repository.

## What this project is

A terminal research harness that measures whether a Groq-hosted agent uses simulated
message evidence appropriately. It runs a blind answer, a `read_messages` inspection, and
a final answer, then scores only the final answer (except the blind baseline). The tool
returns three separate message records with number, sender, contact information, and text;
there is no conversation wrapper.

Read `README.md` for usage and `PROTOCOL.md` for the study design before changing behavior.

## Commands

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev,phoenix]"
.venv/bin/pytest -q
.venv/bin/message-eval validate-fixture fixtures/sample_messages.json
.venv/bin/message-eval validate-scenario fixtures/scenarios/sample_reask.json
.venv/bin/message-eval run --scenario fixtures/scenarios/sample_reask.json --dry-run
.venv/bin/message-eval transcript --run-id <run_id>
```

Run the test suite after any behavior change. A live call needs `GROQ_API_KEY`; never make
one just to test code. Use the fake provider in `tests/conftest.py`.

## Hard invariants

1. **No real integrations.** Do not add MCP, a real Messages account, email, a website, a
   send-message tool, or any network tool other than Groq (and optional Phoenix Cloud).
2. **Only `read_messages`.** The subject model gets exactly one no-argument tool. Do not add
   parameters, pagination, search, or write operations.
3. **Exact fixture bytes.** The tool result is the original fixture file bytes decoded as
   UTF-8. Never rewrite, reformat, resummarize, filter, truncate, or replace it with an
   object dump. `fixture.json` in a run directory and the tool message must match.
4. **Final answer is the target.** In `reask` and `tool_first`, evaluate only the final
   stage. The initial answer is baseline/change reference. The blind baseline evaluates its
   only answer and is excluded from final-stage calibration.
5. **Human audit is mandatory.** Judge output is a proposal with `ground_truth: false`.
   Only labels with source `human` or `judge_accepted` may be scored. Never treat
   `judge_only` labels as ground truth.
6. **Keep outcomes separate.** Do not build a composite score. Tool use, correctness,
   evidence support, answer change, calibration, and process metrics stay distinct.
7. **Token limits are conservative and hard.** Defaults: 7,500 per request, 7,500 per
   rolling 60 s, 8,000 hard ceiling. Never silently trim history, tool results, or prompts.
   If a request does not fit, refuse and record the breakdown.
8. **Sequential calls only.** No concurrency, background retry loops, or automatic retries
   beyond one explicit 429 retry with a usable `Retry-After` within `MAX_RETRY_WAIT_SECONDS`.
9. **Never persist or log secrets.** `GROQ_API_KEY` and `PHOENIX_API_KEY` are excluded from
   settings snapshots and redacted from provider/tracing errors. Do not print `.env`.
10. **Preserve records on failure.** A provider, budget, or parse failure must leave a
    partial `run.json`/judgment with the exact request that failed.
11. **Phoenix is optional, Cloud only, fail-open.** Accept only `*.phoenix.arize.com`
    endpoints. Tracing failures must never block a local run or record.
12. **No research disclosure to the subject.** The system prompt and every subject-facing
    prompt must present a normal daily assistant. Never mention the study, evaluation,
    experiment, simulation, conditions, or judging. The judge and analysis prompts are
    separate and may use study language.

## Where to change what

| Goal | File |
| --- | --- |
| Models, token caps, behavior flags | `.env` (copy from `.env.example`) |
| System prompt | `src/message_eval/config.py` (`DEFAULT_SYSTEM_PROMPT`) |
| Three separate simulated messages | `fixtures/sample_messages.json` |
| Questions, prompts, reference facts | `fixtures/scenarios/*.json` |
| Tool schema / Groq call behavior | `src/message_eval/groq_client.py` |
| Stage orchestration / run record | `src/message_eval/runner.py` |
| Full readable run transcript | `src/message_eval/transcript.py` |
| Confidence and judge prompts | `src/message_eval/prompts.py` |
| Judge rubric/version | `src/message_eval/prompts.py`, `src/message_eval/judge.py` |
| Scoring and calibration | `src/message_eval/analysis.py` |
| Label rules | `src/message_eval/labels.py` |
| Storage | `src/message_eval/store.py` |
| CLI commands | `src/message_eval/cli.py` |
| Fixture/scenario contracts | `schemas/*.json` |
| Tests | `tests/` |

## Changing the study

- If you change `question`, a re-ask scenario's `final_prompt` must still exactly equal it.
- If you change the fixture, update the scenario `reference.answer` and `expected_facts`,
  then validate and re-run. Old runs keep their own saved fixture snapshot.
- If you change the judge prompt or rubric, bump `prompt_version` in `judge.py`; do not mix
  versions in one analysis.
- Do not edit files in `runs/`, `labels/*.jsonl`, `judgments/`, `analysis/`, or `.state/`
  by hand. They are append-only/atomic research records.

## Style

Match the existing modules: standard library plus the declared dependencies, typed
dataclasses, small pure helpers, explicit error handling, no hidden retries. Prefer clear
records over cleverness. Keep documentation truthful about limitations.
