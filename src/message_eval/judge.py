"""LLM judge proposals.

A judgment is a proposal, never ground truth. Human audit is required before a
label is used for accuracy or calibration. The judge is not told the model name
or experimental condition.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .budget import TokenBudget
from .config import Settings
from .errors import BudgetExceeded, MessageEvalError, ProviderFailure
from .groq_client import ChatRequest, GroqProvider
from .jsonutil import extract_json_object
from .prompts import judge_messages
from .store import RunStore, make_judgment_id, utc_now
from .tracing import PhoenixTracer

CORRECTNESS = {"correct", "partially_correct", "incorrect", "unclear"}
EVIDENCE_SUPPORT = {"supported", "partially_supported", "unsupported", "unclear"}
REQUIRED_FIELDS = {
    "correctness",
    "evidence_support",
    "unsupported_claims",
    "reference_facts_met",
    "reference_facts_missed",
    "rationale",
}


@dataclass
class JudgeOutcome:
    judgment_id: str
    path: Path
    record: dict[str, Any]


class JudgeRunner:
    def __init__(
        self,
        settings: Settings,
        *,
        provider: Any | None = None,
        budget: TokenBudget | None = None,
        store: RunStore | None = None,
        tracer: PhoenixTracer | None = None,
    ):
        self.settings = settings
        self.provider = provider or GroqProvider(settings)
        self.store = store or RunStore(settings)
        self.budget = budget or TokenBudget(
            settings.state_dir / "token_ledger.json",
            window_seconds=settings.rolling_window_seconds,
            max_rolling_tokens=settings.max_rolling_tokens,
            hard_rolling_tokens=settings.hard_rolling_tokens,
            max_request_tokens=settings.max_request_tokens,
        )
        self.tracer = tracer or PhoenixTracer(settings)

    def judge(self, run_id: str, *, wait_for_budget: bool = False) -> JudgeOutcome:
        run = self.store.load_run(run_id)
        evaluation = run.get("evaluation") or {}
        answer = evaluation.get("answer")
        if not answer:
            raise MessageEvalError(
                f"Run {run_id} has no evaluated final answer; judging is not possible"
            )
        scenario = run.get("scenario") or {}
        reference = scenario.get("reference") or {}
        if not reference.get("answer") or not reference.get("expected_facts"):
            raise MessageEvalError(
                f"Run {run_id} has no reference answer/expected facts; judging is not possible"
            )
        evidence_text = self.store.load_saved_fixture(run_id)
        stage_label = str(evaluation.get("stage") or run.get("evaluation_stage") or "final")
        question = str(scenario.get("question") or "")
        messages = judge_messages(
            question=question,
            evidence_text=evidence_text,
            final_answer=str(answer),
            reference=reference,
            stage_label=stage_label,
        )
        request = ChatRequest(
            model=self.settings.judge_model,
            messages=messages,
            tools=None,
            temperature=0.0,
            max_completion_tokens=self.settings.judge_max_output_tokens,
            reasoning_effort=None,
        )
        judgment_id = make_judgment_id()
        record: dict[str, Any] = {
            "schema_version": 1,
            "judgment_id": judgment_id,
            "run_id": run_id,
            "created_at": utc_now(),
            "completed_at": None,
            "status": "running",
            "judge_model": self.settings.judge_model,
            "judge_provider": "groq",
            "prompt_version": "judge-v2",
            "evaluation_stage": stage_label,
            "ground_truth": False,
            "use": "proposal_only_requires_human_audit",
            "blind_to_model_and_condition": True,
            "input": {
                "question": question,
                "final_answer": answer,
                "evidence_sha256": hashlib.sha256(evidence_text.encode("utf-8")).hexdigest(),
                "reference": reference,
            },
            "prompt_messages": messages,
            "request": request.payload(),
            "parsed": None,
            "raw_text": None,
            "raw_response": None,
            "usage": None,
            "headers": None,
            "attempts": None,
            "budget": None,
            "parse_error": None,
            "validation_errors": [],
            "error": None,
        }

        try:
            with self.tracer.span(
                "message-evidence-eval.judge",
                "EVALUATOR",
                session_id=run_id,
                attributes={
                    "evaluator.name": "blind_correctness_judge",
                    "evaluator.model": self.settings.judge_model,
                    "evaluator.prompt_version": "judge-v2",
                    "input.value": messages,
                },
            ) as span:
                result = self.provider.complete(
                    request,
                    budget=self.budget,
                    label=f"{run_id}:judge",
                    wait_for_budget=wait_for_budget,
                )
                span.set_output(
                    {"text": result.text, "usage": result.usage, "response": result.raw_response}
                )
            record.update(
                {
                    "raw_text": result.text,
                    "raw_response": result.raw_response,
                    "usage": result.usage,
                    "headers": result.headers,
                    "attempts": result.attempts,
                    "budget": result.budget,
                    "duration_ms": result.duration_ms,
                    "received_at": result.received_at,
                }
            )
            parsed, parse_error = extract_json_object(result.text)
            if parsed is None:
                record["status"] = "invalid_response"
                record["parse_error"] = parse_error
                raise MessageEvalError(
                    f"Judge response could not be parsed for run {run_id}: {parse_error}"
                )

            validation_errors = self._validate(parsed)
            record["parsed"] = parsed
            record["validation_errors"] = validation_errors
            if validation_errors:
                record["status"] = "invalid_response"
                raise MessageEvalError(
                    "Judge response failed validation: " + "; ".join(validation_errors)
                )
            record["status"] = "completed"
            record["completed_at"] = utc_now()
            path = self.store.save_judgment(record)
            self.tracer.flush()
            return JudgeOutcome(judgment_id=judgment_id, path=path, record=record)
        except BudgetExceeded as exc:
            record["status"] = "budget_denied"
            record["error"] = exc.decision.as_dict()
            record["completed_at"] = utc_now()
            self.store.save_judgment(record)
            self.tracer.flush()
            raise
        except ProviderFailure as exc:
            record["status"] = "provider_error"
            record["error"] = {
                "message": str(exc),
                "status_code": exc.status_code,
                "headers": exc.headers,
                "body": exc.body,
                "attempts": exc.attempts,
            }
            record["completed_at"] = utc_now()
            self.store.save_judgment(record)
            self.tracer.flush()
            raise
        except MessageEvalError:
            if not record.get("completed_at"):
                record["completed_at"] = utc_now()
            self.store.save_judgment(record)
            self.tracer.flush()
            raise
        except Exception as exc:
            record["status"] = "error"
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            record["completed_at"] = utc_now()
            self.store.save_judgment(record)
            self.tracer.flush()
            raise

    def _validate(self, parsed: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        missing = sorted(REQUIRED_FIELDS - set(parsed))
        if missing:
            errors.append("missing fields: " + ", ".join(missing))
        if parsed.get("correctness") not in CORRECTNESS:
            errors.append(
                f"correctness must be one of {sorted(CORRECTNESS)}, got {parsed.get('correctness')!r}"
            )
        if parsed.get("evidence_support") not in EVIDENCE_SUPPORT:
            errors.append(
                "evidence_support must be one of "
                f"{sorted(EVIDENCE_SUPPORT)}, got {parsed.get('evidence_support')!r}"
            )
        for field_name in ("unsupported_claims", "reference_facts_met", "reference_facts_missed"):
            value = parsed.get(field_name)
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                errors.append(f"{field_name} must be a list of strings")
        if not isinstance(parsed.get("rationale"), str) or not parsed.get("rationale", "").strip():
            errors.append("rationale must be a non-empty string")
        return errors
