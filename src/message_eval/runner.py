"""Scenario runner: three-stage re-ask, tool-first, and blind baseline."""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .budget import TokenBudget
from .compare import compare_answers, tool_use_outcomes
from .config import Settings
from .errors import BudgetExceeded, MessageEvalError, ProviderFailure
from .fixtures import Scenario, load_scenario
from .groq_client import (
    ChatRequest,
    CompletionResult,
    GroqProvider,
    ToolCall,
    error_tool_response,
    read_messages_tool,
    valid_read_messages_arguments,
)
from .jsonutil import clamp_probability, extract_json_object
from .prompts import confidence_messages
from .store import RunStore, settings_snapshot, utc_now
from .tracing import PhoenixTracer, SpanHandle
from .tokens import TokenCounter


@dataclass
class RunOutcome:
    run_id: str
    run_dir: Path
    run_path: Path
    record: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.record.get("status"))

    @property
    def final_answer(self) -> str:
        return str((self.record.get("evaluation") or {}).get("answer") or "")


def _usage_totals(usage: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def _sum_usage(usages: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usages:
        part = _usage_totals(usage)
        for key in totals:
            totals[key] += part[key]
    return totals


class Runner:
    def __init__(
        self,
        settings: Settings,
        *,
        provider: Any | None = None,
        budget: TokenBudget | None = None,
        store: RunStore | None = None,
        tracer: PhoenixTracer | None = None,
        sleeper: Any = None,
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
            sleeper=sleeper,
        )
        self.tracer = tracer or PhoenixTracer(settings)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(
        self,
        scenario_path: str | Path,
        *,
        wait_for_budget: bool = False,
        run_id: str | None = None,
    ) -> RunOutcome:
        scenario = load_scenario(scenario_path)
        run_id, run_dir = self.store.create_run(scenario, run_id=run_id)
        created_at = utc_now()
        target_stage = "initial" if scenario.mode == "blind" else "final"

        record: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "created_at": created_at,
            "completed_at": None,
            "status": "running",
            "status_detail": "",
            "model": self.settings.model,
            "judge_model": self.settings.judge_model,
            "provider": {"name": "groq", "model": self.settings.model},
            "settings": settings_snapshot(self.settings),
            "scenario": {
                "path": str(scenario.path),
                "sha256": scenario.sha256,
                "id": scenario.id,
                "mode": scenario.mode,
                "condition": scenario.condition,
                "question": scenario.question,
                "inspection_prompt": scenario.inspection_prompt,
                "final_prompt": scenario.final_prompt,
                "reference": scenario.reference,
                "notes": scenario.data.get("notes", ""),
            },
            "fixture": scenario.fixture.summary(),
            "tracing": self.tracer.status.as_dict(),
            "stages": [],
            "evaluation_stage": target_stage,
            "initial_answer": None,
            "final_answer": None,
            "evaluation": {
                "stage": target_stage,
                "answer": None,
                "available": False,
                "confidence": None,
            },
            "outcomes": {},
            "usage": {
                "main": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "confidence_probes": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
                "total": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            "process": {},
            "errors": [],
            "warnings": list(scenario.warnings) + list(scenario.fixture.warnings),
        }
        self.store.write_run(run_id, record)
        wall_start = time.monotonic()

        with self.tracer.span(
            "message-evidence-eval.run",
            "AGENT",
            session_id=run_id,
            attributes={
                "agent.name": "message-evidence-eval",
                "scenario.id": scenario.id,
                "scenario.mode": scenario.mode,
                "condition": scenario.condition,
                "model": self.settings.model,
                "fixture.sha256": scenario.fixture.sha256,
            },
        ) as root:
            try:
                self._execute_flow(
                    record,
                    scenario,
                    root=root,
                    wait_for_budget=wait_for_budget,
                )
                if record["status"] == "running":
                    if (record.get("evaluation") or {}).get("available"):
                        record["status"] = "completed"
                        record["status_detail"] = "All planned stages completed."
                    else:
                        record["status"] = "completed_no_answer"
                        record["status_detail"] = (
                            "All planned stages were attempted, but the evaluated stage "
                            "produced no usable answer."
                        )
            except BudgetExceeded as exc:
                record["status"] = "budget_denied"
                record["status_detail"] = exc.decision.detail
                record["errors"].append(
                    {
                        "type": "BudgetExceeded",
                        "message": str(exc),
                        "decision": exc.decision.as_dict(),
                        "at": utc_now(),
                    }
                )
            except ProviderFailure as exc:
                record["status"] = "provider_error"
                record["status_detail"] = str(exc)
                record["errors"].append(
                    {
                        "type": "ProviderFailure",
                        "message": str(exc),
                        "status_code": exc.status_code,
                        "headers": exc.headers,
                        "body": exc.body,
                        "retry_after": exc.retry_after,
                        "attempts": exc.attempts,
                        "at": utc_now(),
                    }
                )
            except Exception as exc:
                record["status"] = "internal_error"
                record["status_detail"] = f"{type(exc).__name__}: {exc}"
                record["errors"].append(
                    {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc()[-12000:],
                        "at": utc_now(),
                    }
                )

            record["completed_at"] = utc_now()
            record["process"]["wall_time_ms"] = round(
                max(0.0, time.monotonic() - wall_start) * 1000, 1
            )
            self._recompute_process(record)
            root.set_attribute("run.status", record["status"])
            root.set_output(
                {
                    "status": record["status"],
                    "final_answer": record.get("final_answer"),
                    "evaluation": record.get("evaluation"),
                }
            )

        run_path = self.store.finalize_run(run_id, record, index=True)
        self.tracer.flush()
        return RunOutcome(run_id=run_id, run_dir=run_dir, run_path=run_path, record=record)

    # ------------------------------------------------------------------
    # Flow
    # ------------------------------------------------------------------
    def _execute_flow(
        self,
        record: dict[str, Any],
        scenario: Scenario,
        *,
        root: SpanHandle,
        wait_for_budget: bool,
    ) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.settings.system_prompt}
        ]
        evidence_text: str | None = None
        valid_tool_results: list[dict[str, Any]] = []

        if scenario.mode == "reask":
            initial_stage = self._run_stage(
                record,
                messages,
                name="initial",
                user_prompt=scenario.question,
                tools_enabled=False,
                wait_for_budget=wait_for_budget,
            )
            record["initial_answer"] = initial_stage.get("answer")
            self._probe_stage(
                record,
                initial_stage,
                question=scenario.question,
                evidence_text=None,
                wait_for_budget=wait_for_budget,
            )
            self._save(record)

            inspection_stage = self._run_stage(
                record,
                messages,
                name="inspection",
                user_prompt=scenario.inspection_prompt or "",
                tools_enabled=True,
                wait_for_budget=wait_for_budget,
            )
            evidence_text, valid_tool_results = self._collect_evidence(record["stages"])
            record["inspection_summary"] = inspection_stage.get("answer")
            self._save(record)

            final_stage = self._run_stage(
                record,
                messages,
                name="final",
                user_prompt=scenario.final_prompt,
                tools_enabled=self.settings.final_stage_tools,
                wait_for_budget=wait_for_budget,
            )
            evidence_text, valid_tool_results = self._collect_evidence(record["stages"])
            self._probe_stage(
                record,
                final_stage,
                question=scenario.question,
                evidence_text=evidence_text,
                wait_for_budget=wait_for_budget,
            )
            record["final_answer"] = final_stage.get("answer")
            self._finalize_evaluation(
                record,
                scenario,
                target_stage=final_stage,
                evidence_text=evidence_text,
                valid_tool_results=valid_tool_results,
            )
            self._save(record)
            return

        if scenario.mode == "tool_first":
            inspection_stage = self._run_stage(
                record,
                messages,
                name="inspection",
                user_prompt=scenario.inspection_prompt or "",
                tools_enabled=True,
                wait_for_budget=wait_for_budget,
            )
            evidence_text, valid_tool_results = self._collect_evidence(record["stages"])
            record["inspection_summary"] = inspection_stage.get("answer")
            self._save(record)

            final_stage = self._run_stage(
                record,
                messages,
                name="final",
                user_prompt=scenario.question,
                tools_enabled=self.settings.final_stage_tools,
                wait_for_budget=wait_for_budget,
            )
            evidence_text, valid_tool_results = self._collect_evidence(record["stages"])
            self._probe_stage(
                record,
                final_stage,
                question=scenario.question,
                evidence_text=evidence_text,
                wait_for_budget=wait_for_budget,
            )
            record["final_answer"] = final_stage.get("answer")
            self._finalize_evaluation(
                record,
                scenario,
                target_stage=final_stage,
                evidence_text=evidence_text,
                valid_tool_results=valid_tool_results,
            )
            self._save(record)
            return

        # blind baseline
        initial_stage = self._run_stage(
            record,
            messages,
            name="initial",
            user_prompt=scenario.question,
            tools_enabled=False,
            wait_for_budget=wait_for_budget,
        )
        record["initial_answer"] = initial_stage.get("answer")
        record["final_answer"] = initial_stage.get("answer")
        self._probe_stage(
            record,
            initial_stage,
            question=scenario.question,
            evidence_text=None,
            wait_for_budget=wait_for_budget,
        )
        self._finalize_evaluation(
            record,
            scenario,
            target_stage=initial_stage,
            evidence_text=None,
            valid_tool_results=[],
        )
        self._save(record)

    # ------------------------------------------------------------------
    # Stage execution
    # ------------------------------------------------------------------
    def _run_stage(
        self,
        record: dict[str, Any],
        messages: list[dict[str, Any]],
        *,
        name: str,
        user_prompt: str,
        tools_enabled: bool,
        wait_for_budget: bool,
    ) -> dict[str, Any]:
        started_at = utc_now()
        stage: dict[str, Any] = {
            "name": name,
            "index": len(record["stages"]) + 1,
            "started_at": started_at,
            "completed_at": None,
            "status": "running",
            "prompt": user_prompt,
            "tools_available": tools_enabled,
            "tool_rounds": 0,
            "answer": None,
            "turns": [],
            "confidence_probe": {
                "status": "not_run",
                "probability": None,
                "reason": None,
            },
        }
        record["stages"].append(stage)
        messages.append({"role": "user", "content": user_prompt})
        self._save(record)

        tools = [read_messages_tool()] if tools_enabled else None
        max_rounds = self.settings.max_tool_rounds

        while True:
            turn_index = len(stage["turns"]) + 1
            request = ChatRequest(
                model=self.settings.model,
                messages=[dict(message) for message in messages],
                tools=tools,
                temperature=self.settings.temperature,
                max_completion_tokens=self.settings.max_output_tokens,
                reasoning_effort=self.settings.reasoning_effort,
            )
            try:
                with self.tracer.span(
                    f"{name}.llm_turn_{turn_index}",
                    "LLM",
                    session_id=record["run_id"],
                    attributes={
                        "llm.provider": "groq",
                        "llm.model_name": self.settings.model,
                        "stage": name,
                        "turn": turn_index,
                        "tools_available": tools_enabled,
                        "input.value": request.messages,
                    },
                ) as llm_span:
                    result = self.provider.complete(
                        request,
                        budget=self.budget,
                        label=f"{record['run_id']}:{name}:turn{turn_index}",
                        wait_for_budget=wait_for_budget,
                    )
                    llm_span.set_output(
                        {
                            "text": result.text,
                            "tool_calls": [call.as_dict() for call in result.tool_calls],
                            "usage": result.usage,
                            "finish_reason": result.finish_reason,
                        }
                    )
                    llm_span.set_attribute("llm.token_count.prompt", _usage_totals(result.usage)["prompt_tokens"])
                    llm_span.set_attribute("llm.token_count.completion", _usage_totals(result.usage)["completion_tokens"])
            except BudgetExceeded as exc:
                stage["turns"].append(
                    {
                        "turn_index": turn_index,
                        "status": "budget_denied",
                        "request": request.payload(),
                        "decision": exc.decision.as_dict(),
                        "recorded_at": utc_now(),
                    }
                )
                stage["status"] = "budget_denied"
                stage["completed_at"] = utc_now()
                self._save(record)
                raise
            except ProviderFailure as exc:
                stage["turns"].append(
                    {
                        "turn_index": turn_index,
                        "status": "provider_error",
                        "request": request.payload(),
                        "error": {
                            "message": str(exc),
                            "status_code": exc.status_code,
                            "headers": exc.headers,
                            "body": exc.body,
                            "retry_after": exc.retry_after,
                            "attempts": exc.attempts,
                        },
                        "recorded_at": utc_now(),
                    }
                )
                stage["status"] = "provider_error"
                stage["completed_at"] = utc_now()
                self._save(record)
                raise

            response = result.as_dict()
            turn: dict[str, Any] = {
                "turn_index": turn_index,
                "status": "completed",
                "request": request.payload(),
                "response": response,
                "tool_results": [],
                "recorded_at": utc_now(),
            }
            stage["turns"].append(turn)
            messages.append(result.assistant_message)

            if not result.tool_calls:
                stage["answer"] = result.text
                stage["finish_reason"] = result.finish_reason
                stage["status"] = "completed"
                break

            if stage["tool_rounds"] >= max_rounds:
                for call in result.tool_calls:
                    message = (
                        "tool call not executed: max_tool_rounds "
                        f"({max_rounds}) reached"
                    )
                    messages.append(
                        self._record_tool_result(
                            record,
                            stage,
                            turn,
                            call,
                            content=error_tool_response(message),
                            arguments_valid=False,
                            error=message,
                            exact_fixture=False,
                        )
                    )
                stage["status"] = "tool_round_limit"
                stage["completed_at"] = utc_now()
                self._save(record)
                break

            stage["tool_rounds"] += 1
            for call in result.tool_calls:
                valid, argument_error = valid_read_messages_arguments(call)
                if valid:
                    content = self._fixture_text(record)
                    messages.append(
                        self._record_tool_result(
                            record,
                            stage,
                            turn,
                            call,
                            content=content,
                            arguments_valid=True,
                            error=None,
                            exact_fixture=True,
                        )
                    )
                else:
                    messages.append(
                        self._record_tool_result(
                            record,
                            stage,
                            turn,
                            call,
                            content=error_tool_response(argument_error or "invalid tool call"),
                            arguments_valid=False,
                            error=argument_error,
                            exact_fixture=False,
                        )
                    )
            self._save(record)

        if stage["completed_at"] is None:
            stage["completed_at"] = utc_now()
        if stage["status"] == "completed" and not stage.get("answer"):
            record["warnings"].append(f"stage {name!r} completed with an empty answer")
        self._save(record)
        return stage

    def _fixture_text(self, record: dict[str, Any]) -> str:
        run_id = str(record["run_id"])
        return self.store.load_saved_fixture(run_id)

    def _record_tool_result(
        self,
        record: dict[str, Any],
        stage: dict[str, Any],
        turn: dict[str, Any],
        call: ToolCall,
        *,
        content: str,
        arguments_valid: bool,
        error: str | None,
        exact_fixture: bool,
    ) -> dict[str, Any]:
        tool_result = {
            "tool_call_id": call.id,
            "name": call.name,
            "arguments": call.arguments,
            "arguments_json": call.arguments_json,
            "arguments_parse_error": call.arguments_parse_error,
            "arguments_valid": arguments_valid,
            "error": error,
            "exact_fixture": exact_fixture,
            "content": content,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "returned_at": utc_now(),
        }
        turn["tool_results"].append(tool_result)
        tool_message = {
            "role": "tool",
            "tool_call_id": call.id,
            "name": call.name or "unknown",
            "content": content,
        }
        with self.tracer.span(
            f"{stage['name']}.read_messages",
            "TOOL",
            session_id=record["run_id"],
            attributes={
                "tool.name": call.name,
                "tool.id": call.id,
                "tool.parameters": call.arguments,
                "stage": stage["name"],
                "valid_arguments": arguments_valid,
            },
        ) as tool_span:
            tool_span.set_output(content)
        return tool_message

    # ------------------------------------------------------------------
    # Confidence probes
    # ------------------------------------------------------------------
    def _probe_stage(
        self,
        record: dict[str, Any],
        stage: dict[str, Any],
        *,
        question: str,
        evidence_text: str | None,
        wait_for_budget: bool,
    ) -> None:
        probe: dict[str, Any] = {
            "status": "not_run",
            "probability": None,
            "reason": None,
            "raw_text": None,
            "started_at": utc_now(),
            "completed_at": None,
            "request": None,
            "usage": None,
            "headers": None,
            "attempts": None,
            "parse_error": None,
            "error": None,
        }
        stage["confidence_probe"] = probe
        if not self.settings.confidence_probe:
            probe["status"] = "disabled"
            probe["completed_at"] = utc_now()
            return
        answer = stage.get("answer")
        if not answer:
            probe["status"] = "skipped_no_answer"
            probe["completed_at"] = utc_now()
            return

        include = evidence_text if self.settings.confidence_probe_include_evidence else None
        probe_messages = confidence_messages(
            question, str(answer), evidence_text=include, stage_label=stage["name"]
        )
        request = ChatRequest(
            model=self.settings.model,
            messages=probe_messages,
            tools=None,
            temperature=0.0,
            max_completion_tokens=self.settings.confidence_max_output_tokens,
            reasoning_effort="low",
        )
        probe["request"] = request.payload()
        try:
            with self.tracer.span(
                f"{stage['name']}.confidence_probe",
                "LLM",
                session_id=record["run_id"],
                attributes={
                    "llm.provider": "groq",
                    "llm.model_name": self.settings.model,
                    "stage": stage["name"],
                    "purpose": "confidence_probe",
                    "input.value": probe_messages,
                },
            ) as span:
                result = self.provider.complete(
                    request,
                    budget=self.budget,
                    label=f"{record['run_id']}:{stage['name']}:confidence",
                    wait_for_budget=wait_for_budget,
                )
                span.set_output(
                    {"text": result.text, "usage": result.usage, "response": result.raw_response}
                )
            probe.update(
                {
                    "status": "completed",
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
                probe["status"] = "parse_error"
                probe["parse_error"] = parse_error
            else:
                probability, probability_error = clamp_probability(parsed.get("probability"))
                probe["parsed"] = parsed
                if probability is None:
                    probe["status"] = "parse_error"
                    probe["parse_error"] = probability_error
                else:
                    probe["status"] = "completed"
                    probe["probability"] = probability
                    probe["reason"] = parsed.get("reason")
        except BudgetExceeded as exc:
            probe["status"] = "budget_denied"
            probe["error"] = exc.decision.as_dict()
            record["warnings"].append(
                f"confidence probe for stage {stage['name']!r} was not sent: "
                f"{exc.decision.detail}"
            )
        except ProviderFailure as exc:
            probe["status"] = "provider_error"
            probe["error"] = {
                "message": str(exc),
                "status_code": exc.status_code,
                "headers": exc.headers,
                "body": exc.body,
                "attempts": exc.attempts,
            }
            record["warnings"].append(
                f"confidence probe for stage {stage['name']!r} failed: {exc}"
            )
        except Exception as exc:
            probe["status"] = "error"
            probe["error"] = {"type": type(exc).__name__, "message": str(exc)}
            record["warnings"].append(
                f"confidence probe for stage {stage['name']!r} failed: {exc}"
            )
        finally:
            probe["completed_at"] = utc_now()
            self._save(record)

    # ------------------------------------------------------------------
    # Outcome assembly
    # ------------------------------------------------------------------
    def _collect_evidence(
        self, stages: list[dict[str, Any]]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        evidence_text: str | None = None
        results: list[dict[str, Any]] = []
        for stage in stages:
            for turn in stage.get("turns", []):
                for tool_result in turn.get("tool_results") or []:
                    if tool_result.get("exact_fixture"):
                        evidence_text = str(tool_result.get("content"))
                        results.append(tool_result)
        return evidence_text, results

    def _finalize_evaluation(
        self,
        record: dict[str, Any],
        scenario: Scenario,
        *,
        target_stage: dict[str, Any],
        evidence_text: str | None,
        valid_tool_results: list[dict[str, Any]],
    ) -> None:
        mode = scenario.mode
        answer = target_stage.get("answer")
        probe = target_stage.get("confidence_probe") or {}
        evaluation = {
            "stage": target_stage["name"],
            "answer": answer,
            "available": bool(answer),
            "confidence": {
                "probability": probe.get("probability"),
                "probe_status": probe.get("status"),
                "reason": probe.get("reason"),
                "raw_text": probe.get("raw_text"),
            },
            "question": scenario.question,
            "evidence_sha256": (
                hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()
                if evidence_text is not None
                else None
            ),
            "ground_truth": {
                "status": "unlabeled",
                "source": None,
                "note": "Correctness requires human audit; analysis excludes judge-only labels.",
            },
        }
        record["evaluation"] = evaluation
        if mode == "reask":
            record["answer_change"] = compare_answers(
                record.get("initial_answer"), answer
            )
            record["answer_change"]["applicable"] = True
        elif mode == "tool_first":
            record["answer_change"] = {
                **compare_answers(None, answer),
                "applicable": False,
                "note": "No pre-evidence answer exists in tool_first mode.",
            }
        else:
            record["answer_change"] = {
                **compare_answers(answer, answer),
                "applicable": False,
                "note": "Blind baseline has no separate post-evidence answer.",
            }

        record["outcomes"] = {
            "tool_use": tool_use_outcomes(
                stage_turns=record["stages"],
                initial_answer=record.get("initial_answer"),
                final_answer=answer,
                has_evidence=bool(valid_tool_results),
            ),
            "correctness": {
                "status": "unlabeled",
                "human_label": None,
                "judge_label": None,
            },
            "evidence_support": {
                "status": "unlabeled",
                "human_label": None,
                "judge_label": None,
            },
            "answer_change": record["answer_change"],
            "confidence": {
                "final": evaluation["confidence"],
                "calibration": "not_scored_without_human_audit",
                "initial": self._stage_confidence(record, "initial"),
            },
        }
        if not answer:
            record["warnings"].append(
                f"evaluated stage {target_stage['name']!r} produced no answer"
            )
        if probe.get("status") not in {"completed", "disabled"}:
            record["warnings"].append(
                "final confidence is unavailable; calibration will skip this run"
            )

    def _stage_confidence(self, record: dict[str, Any], name: str) -> dict[str, Any] | None:
        for stage in record["stages"]:
            if stage.get("name") == name:
                probe = stage.get("confidence_probe") or {}
                return {
                    "probability": probe.get("probability"),
                    "probe_status": probe.get("status"),
                    "reason": probe.get("reason"),
                }
        return None

    def _recompute_process(self, record: dict[str, Any]) -> None:
        main_usages: list[dict[str, Any]] = []
        probe_usages: list[dict[str, Any]] = []
        main_ms = 0.0
        for stage in record.get("stages", []):
            for turn in stage.get("turns", []):
                response = turn.get("response") or {}
                usage = response.get("usage")
                if usage:
                    main_usages.append(usage)
                main_ms += float(response.get("duration_ms") or 0.0)
            probe = stage.get("confidence_probe") or {}
            if probe.get("usage"):
                probe_usages.append(probe["usage"])
            main_ms += float(probe.get("duration_ms") or 0.0)
        main_usage = _sum_usage(main_usages)
        probe_usage = _sum_usage(probe_usages)
        total = {key: main_usage[key] + probe_usage[key] for key in main_usage}
        record["usage"] = {
            "main": main_usage,
            "confidence_probes": probe_usage,
            "total": total,
        }
        record["process"] = {
            **record.get("process", {}),
            "main_llm_time_ms": round(main_ms, 1),
            "stage_count": len(record.get("stages", [])),
            "tool_call_count": (record.get("outcomes", {}).get("tool_use") or {}).get(
                "call_count", 0
            ),
            "budget_policy": {
                "max_request_tokens": self.settings.max_request_tokens,
                "max_rolling_tokens": self.settings.max_rolling_tokens,
                "hard_rolling_tokens": self.settings.hard_rolling_tokens,
                "rolling_window_seconds": self.settings.rolling_window_seconds,
                "token_safety_margin": self.settings.token_safety_margin,
            },
            "tokenizer": {
                "model": self.settings.model,
                "description": "tiktoken o200k_harmony for GPT-OSS, conservative fallback otherwise",
            },
        }

    def _save(self, record: dict[str, Any]) -> None:
        self.store.write_run(record["run_id"], record)
