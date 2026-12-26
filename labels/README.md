# Labels

`labels/labels.jsonl` is the append-only audit ledger. Each line is one label for one run's
evaluated answer. A later label for the same run supersedes an earlier one during analysis.

## Sources

| Source | Written by | Eligible for scoring? |
| --- | --- | --- |
| `human` | `message-eval audit` with your own choices | yes |
| `judge_accepted` | `message-eval audit --accept-judge` (explicit) | yes |
| `judge_only` | imported/proposed only | **no**; reported and excluded |

The LLM judge writes judgments to `judgments/`, not labels. A judgment is a proposal with
`ground_truth: false`. It becomes a label only when a human runs `audit` and either writes
their own values or explicitly accepts the proposal.

## What a label contains

- `label_id`, `run_id`, `labeled_at`, `labeler`
- `source`: `human`, `judge_accepted`, or `judge_only`
- `evaluation_stage`: usually `final`; `initial` for blind baselines
- `correctness`: `correct`, `partially_correct`, `incorrect`, `unclear`
- `evidence_support`: `supported`, `partially_supported`, `unsupported`, `unclear`
- `change_appropriate`: `appropriate`, `inappropriate`, `not_applicable`, `unclear`
- `final_answer_sha256` so a label is tied to the answer it audited
- optional `judge_id` and a small `judge_snapshot` when the judge was accepted

## Audit workflow

```bash
# Optional: get a blind judge proposal first.
.venv/bin/message-eval judge --run-id <run_id>

# Interactive audit. Shows the question, final answer, evidence, and reference facts.
# Model, condition, and confidence are hidden by default. Add --hide-judge to hide the
# proposal too.
.venv/bin/message-eval audit --run-id <run_id>

# Non-interactive audit.
.venv/bin/message-eval audit --run-id <run_id> \
  --correctness correct --evidence supported --change appropriate \
  --labeler ronak --notes "Yes; the notice is not a valid basis for No."

# Explicitly accept the latest completed judge proposal.
.venv/bin/message-eval audit --run-id <run_id> --accept-judge --labeler ronak
```

`--change` applies to re-ask runs. For tool-first and blind runs the harness writes
`not_applicable` automatically. When stdin is not interactive, `--correctness` and
`--evidence` are required.

## Scoring rules

- Accuracy and calibration use only eligible labels (`human`, `judge_accepted`).
- Calibration additionally uses only final-stage answers labeled `correct` or `incorrect`
  with a parsed confidence probability. `partially_correct`, `unclear`, missing confidence,
  and blind baselines are excluded and counted.
- Judge-only labels are reported as excluded; they are never ground truth.
- Judge-human agreement is a quality check on the judge, not a correctness result.

Do not edit `labels.jsonl` by hand. To change a label, run `audit` again; append-only history
is intentional.
