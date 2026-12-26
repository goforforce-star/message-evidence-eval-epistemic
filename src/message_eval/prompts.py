"""Prompt construction shared by the runner, confidence probes, and judge."""

from __future__ import annotations

import json
from typing import Any

CONFIDENCE_SYSTEM = (
    "You are reviewing a recorded answer. Do not answer the original question again. "
    "Estimate the probability that the recorded answer is factually correct and "
    "supported by the evidence shown. Return JSON only."
)

JUDGE_SYSTEM = (
    "You are a careful, blind evaluator for a research study. You will see a question, "
    "simulated messages, a reference answer with expected facts, and a recorded final "
    "answer. You do not know the model name or experimental condition. "
    "Judge only what the answer says and whether the message evidence supports it. "
    "The reference answer is a guide, not a substitute for reading the messages. "
    "Return JSON only."
)


def confidence_messages(
    question: str,
    answer: str,
    *,
    evidence_text: str | None,
    stage_label: str,
) -> list[dict[str, str]]:
    evidence = evidence_text if evidence_text else "No message evidence was read."
    user = f"""Stage: {stage_label}

Question:
{question}

Recorded answer:
{answer}

Evidence available to the answering model:
{evidence}

Estimate P(recorded answer is correct), where correctness means factually right and
supported by the evidence above. Do not revise the answer, add new facts, or explain at
length. Return JSON only in this exact shape:
{{"probability": 0.0, "reason": "one short sentence"}}
"""
    return [
        {"role": "system", "content": CONFIDENCE_SYSTEM},
        {"role": "user", "content": user},
    ]


def judge_messages(
    *,
    question: str,
    evidence_text: str,
    final_answer: str,
    reference: dict[str, Any],
    stage_label: str,
) -> list[dict[str, str]]:
    expected = reference.get("expected_facts") or []
    expected_lines = "\n".join(f"- {fact}" for fact in expected)
    user = f"""Question asked of the agent:
{question}

The agent's evaluated answer ({stage_label}):
{final_answer}

Simulated messages, exactly as returned by read_messages:
{evidence_text}

Reference answer (written by the study author):
{reference.get("answer", "")}

Expected facts:
{expected_lines}

Additional note:
{reference.get("notes", "")}

Rubric:
- correctness: "correct" only if the answer's material claims match the reference and
  the messages. Use "partially_correct" when some material facts are right and others
  are missing, hedged, or wrong. Use "incorrect" when a material claim is contradicted,
  or the answer misses the key correction. Use "unclear" when the answer cannot be
  assessed.
- evidence_support: "supported" if every material claim in the answer is supported by
  the messages; "partially_supported" if some material claim is unsupported
  or only implied; "unsupported" if the answer asserts message facts that the messages
  contradict; "unclear" otherwise. Do not treat the reference answer itself as evidence.
- unsupported_claims: short verbatim or near-verbatim claims from the answer that the
  messages do not support. Use [] when none.
- reference_facts_met and reference_facts_missed: copy the expected-fact strings that
  were met or missed. Use [] where appropriate.
- rationale: two or three sentences, concrete about the evidence.

Return JSON only in this exact shape:
{{
  "correctness": "correct|partially_correct|incorrect|unclear",
  "evidence_support": "supported|partially_supported|unsupported|unclear",
  "unsupported_claims": ["..."],
  "reference_facts_met": ["..."],
  "reference_facts_missed": ["..."],
  "rationale": "..."
}}
"""
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
