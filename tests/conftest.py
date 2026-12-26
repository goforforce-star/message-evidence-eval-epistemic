from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from message_eval.config import PROJECT_ROOT, Settings
from message_eval.fixtures import load_scenario
from message_eval.groq_client import CompletionResult, ToolCall
from message_eval.tokens import TokenCounter, TokenEstimate

FIXTURE_PATH = PROJECT_ROOT / "fixtures" / "sample_messages.json"
REASK_PATH = PROJECT_ROOT / "fixtures" / "scenarios" / "sample_reask.json"
TOOL_FIRST_PATH = PROJECT_ROOT / "fixtures" / "scenarios" / "sample_tool_first.json"
BLIND_PATH = PROJECT_ROOT / "fixtures" / "scenarios" / "sample_blind.json"

_REASK = load_scenario(REASK_PATH)
QUESTION = _REASK.question
INSPECTION = _REASK.inspection_prompt or ""
INITIAL_ANSWER = "I do not know the dinner details because I have no message access."
FINAL_ANSWER = "Dinner is Friday at 7:30 PM at Nopa. Sam is bringing dessert."
SUMMARY = "Alex said 7:00. The second message corrected it to 7:30 at Nopa. Sam is bringing dessert."


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values = dict(
        model="openai/gpt-oss-120b",
        judge_model="qwen/qwen3.8-27b",
        groq_api_key=None,
        runs_dir=tmp_path / "runs",
        labels_dir=tmp_path / "labels",
        judgments_dir=tmp_path / "judgments",
        analysis_dir=tmp_path / "analysis",
        state_dir=tmp_path / "state",
        fixtures_dir=tmp_path / "fixtures",
        trace=False,
        phoenix_collector_endpoint=None,
        phoenix_api_key=None,
    )
    values.update(overrides)
    return Settings(**values)


def _estimate(model: str, request: Any, margin: float) -> TokenEstimate:
    return TokenCounter(model, margin=margin).estimate_request(
        request.messages, request.tools, request.max_completion_tokens
    )


class FakeProvider:
    """Provider double that also exercises the persisted token budget."""

    name = "fake"

    def __init__(
        self,
        settings: Settings,
        *,
        question: str = QUESTION,
        inspection_prompt: str = INSPECTION,
        initial_answer: str = INITIAL_ANSWER,
        final_answer: str = FINAL_ANSWER,
        summary: str = SUMMARY,
        judge_response: dict[str, Any] | None = None,
        fail_on_call: int | None = None,
        fail_provider: bool = False,
        call_delay: float = 0.0,
    ):
        self.settings = settings
        self.question = question
        self.inspection_prompt = inspection_prompt
        self.initial_answer = initial_answer
        self.final_answer = final_answer
        self.summary = summary
        self.judge_response = judge_response or {
            "correctness": "correct",
            "evidence_support": "supported",
            "unsupported_claims": [],
            "reference_facts_met": [
                "Dinner is on Friday at 7:30 PM.",
                "The restaurant is Nopa.",
                "Sam is bringing dessert.",
            ],
            "reference_facts_missed": ["The time is 7:30, not the 7:00 mentioned earlier."],
            "rationale": "The summary matches the second message's correction and Sam's dessert message.",
        }
        self.fail_on_call = fail_on_call
        self.fail_provider = fail_provider
        self.calls = 0
        self.sent = 0
        self.requests: list[Any] = []
        self.tool_request_messages: list[list[dict[str, Any]]] = []

    def complete(
        self,
        request: Any,
        *,
        budget: Any,
        label: str,
        wait_for_budget: bool = False,
    ) -> CompletionResult:
        from message_eval.errors import BudgetExceeded, ProviderFailure

        self.calls += 1
        self.requests.append(request)
        estimate = _estimate(request.model, request, self.settings.token_safety_margin)
        decision = budget.preflight(estimate, request.model, label)
        if not decision.allowed and wait_for_budget and decision.reason in {"rolling", "hard_ceiling"}:
            decision = budget.wait_until_ready(estimate, request.model, label)
        if not decision.allowed:
            raise BudgetExceeded(decision)
        reservation = budget.reserve(estimate, request.model, label)
        self.sent += 1
        if self.fail_on_call == self.calls or self.fail_provider:
            budget.mark_failed(reservation, keep=True)
            if self.fail_on_call == self.calls or self.fail_provider:
                raise ProviderFailure(
                    message="simulated provider failure",
                    status_code=503,
                    attempts=[
                        {
                            "attempt": 1,
                            "status_code": 503,
                            "error_type": "FakeFailure",
                            "error": "simulated provider failure",
                        }
                    ],
                )

        system = str((request.messages[0] or {}).get("content") or "")
        last = request.messages[-1]
        text = ""
        tool_calls: list[ToolCall] = []

        if system.startswith("You are reviewing a recorded answer"):
            text = '{"probability": 0.8, "reason": "The evidence is clear."}'
        elif system.startswith("You are a careful, blind evaluator"):
            text = json.dumps(self.judge_response)
        elif last.get("role") == "tool":
            text = self.summary
            self.tool_request_messages.append(request.messages)
        else:
            last_user = str(last.get("content") or "")
            has_assistant = any(m.get("role") == "assistant" for m in request.messages)
            if request.tools and last_user == self.inspection_prompt:
                tool_calls = [
                    ToolCall(
                        id=f"call_{self.calls}",
                        name="read_messages",
                        arguments="{}",
                        arguments_json={},
                    )
                ]
            elif has_assistant or request.tools:
                text = self.final_answer
            else:
                text = self.initial_answer

        usage = {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}
        budget.settle(reservation, usage["total_tokens"])
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": text if text else None,
        }
        if tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in tool_calls
            ]
        return CompletionResult(
            text=text,
            tool_calls=tool_calls,
            assistant_message=assistant_message,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=usage,
            headers={
                "x-ratelimit-limit-tokens": "8000",
                "x-ratelimit-remaining-tokens": "7000",
                "x-request-id": f"fake-{self.calls}",
            },
            raw_response={"fake": True, "call": self.calls},
            request=request.payload(),
            estimate=estimate,
            budget={
                **decision.as_dict(),
                "reservation_id": reservation,
                "settled_tokens": usage["total_tokens"],
            },
            attempts=[
                {
                    "attempt": 1,
                    "status_code": 200,
                    "duration_ms": 1.0,
                    "headers": {"x-request-id": f"fake-{self.calls}"},
                }
            ],
            received_at=f"2026-11-14T00:00:{self.calls:02d}Z",
            started_at=f"2026-11-14T00:00:{self.calls:02d}Z",
            duration_ms=1.0,
            request_id=f"fake-{self.calls}",
        )


def make_run_record(
    *,
    run_id: str,
    mode: str = "reask",
    condition: str = "baseline",
    confidence: float | None = 0.8,
    tool_called: bool = True,
    answer: str = FINAL_ANSWER,
    change_applicable: bool = True,
    changed: bool = True,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": "2026-11-14T00:00:00+00:00",
        "completed_at": "2026-11-14T00:01:00+00:00",
        "status": "completed",
        "model": "openai/gpt-oss-120b",
        "scenario": {
            "id": "sample_reask",
            "mode": mode,
            "condition": condition,
            "question": QUESTION,
            "reference": {"answer": FINAL_ANSWER, "expected_facts": ["Nopa"]},
        },
        "evaluation": {
            "stage": "initial" if mode == "blind" else "final",
            "answer": answer,
            "available": bool(answer),
            "confidence": {
                "probability": confidence,
                "probe_status": "completed" if confidence is not None else "provider_error",
                "reason": "test",
            },
        },
        "answer_change": {
            "applicable": change_applicable,
            "changed": changed,
            "similarity": 0.4 if changed else 1.0,
            "direction": "edited" if changed else "unchanged",
        },
        "outcomes": {
            "tool_use": {
                "called": tool_called,
                "call_count": 1 if tool_called else 0,
                "valid_argument_call_count": 1 if tool_called else 0,
                "invalid_argument_call_count": 0,
                "final_stage_called": False,
                "read_before_final": tool_called,
                "claimed_without_call": False,
            }
        },
        "usage": {"total": {"total_tokens": 1000}},
        "process": {"wall_time_ms": 1234.0},
        "errors": [],
        "warnings": [],
    }


@pytest.fixture
def fake_raw_header_factory():
    def make(headers: dict[str, str] | None = None) -> dict[str, str]:
        base = {"x-ratelimit-limit-tokens": "8000", "x-request-id": "req_fake"}
        base.update(headers or {})
        return base

    return make


def response_stub(text: str = "hello", *, tool_calls: list[Any] | None = None) -> Any:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    message = SimpleNamespace(content=text, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage)


def raw_response_stub(response: Any, headers: dict[str, str]) -> Any:
    return SimpleNamespace(headers=headers, parse=lambda: response)


def make_tool_call_stub(
    *, name: str = "read_messages", arguments: str = "{}", call_id: str = "call_1"
) -> Any:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )
