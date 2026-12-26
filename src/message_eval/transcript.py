"""Human-readable run transcripts.

The JSON run record is the source of truth. This module turns it into a long,
readable Markdown transcript containing every request message, assistant
response, tool call, and exact tool result. Nothing is truncated.
"""

from __future__ import annotations

import json
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return _json(value)


def _fence(text: str, language: str = "text") -> list[str]:
    return [f"```{language}", text.rstrip("\n"), "```"]


def _message_lines(message: dict[str, Any], index: int) -> list[str]:
    role = str(message.get("role") or "unknown")
    lines = [f"###### Message {index}: `{role}`", ""]
    content = message.get("content")
    if content is not None and content != "":
        lines.extend(_fence(_text(content)))
        lines.append("")
    if message.get("tool_call_id"):
        lines.append(f"- Tool call ID: `{message['tool_call_id']}`")
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        lines.append("- Tool calls in this message:")
        for call in tool_calls:
            if not isinstance(call, dict):
                lines.append(f"  - `{_text(call)}`")
                continue
            function = call.get("function") or {}
            name = function.get("name") if isinstance(function, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            lines.append(f"  - `{name or 'unknown'}` arguments: `{_text(arguments)}`")
    if not lines[-1]:
        lines.append("")
    return lines


def _request_lines(turn: dict[str, Any]) -> list[str]:
    request = turn.get("request") or {}
    messages = request.get("messages") or []
    lines = [
        "**Request messages:**",
        "",
        f"- Model: `{request.get('model')}`",
        f"- Temperature: `{request.get('temperature')}`",
        f"- Max completion tokens: `{request.get('max_completion_tokens')}`",
        f"- Reasoning effort: `{request.get('reasoning_effort')}`",
        "",
    ]
    if not messages:
        lines.append("_No messages recorded._")
        lines.append("")
        return lines
    for index, message in enumerate(messages, 1):
        if isinstance(message, dict):
            lines.extend(_message_lines(message, index))
        else:
            lines.extend([f"###### Message {index}", "", f"`{_text(message)}`", ""])
    return lines


def _response_lines(turn: dict[str, Any]) -> list[str]:
    response = turn.get("response") or {}
    lines = ["**Response:**", ""]
    text = response.get("text")
    if text:
        lines.extend(_fence(_text(text)))
    else:
        lines.append("_No assistant text._")
    lines.append("")
    lines.extend(
        [
            f"- Finish reason: `{response.get('finish_reason')}`",
            f"- Request ID: `{response.get('request_id')}`",
            f"- Started: `{response.get('started_at')}`",
            f"- Received: `{response.get('received_at')}`",
            f"- Duration: `{response.get('duration_ms')}` ms",
            "",
        ]
    )
    usage = response.get("usage")
    if usage:
        lines.extend(["**Usage:**", "", "```json", _json(usage), "```", ""])
    budget = response.get("budget")
    if budget:
        lines.extend(["**Budget:**", "", "```json", _json(budget), "```", ""])
    headers = response.get("headers")
    if headers:
        lines.extend(["**Rate-limit / response headers:**", "", "```json", _json(headers), "```", ""])
    attempts = response.get("attempts")
    if attempts:
        lines.extend(["**Attempts:**", "", "```json", _json(attempts), "```", ""])
    return lines


def _tool_lines(turn: dict[str, Any]) -> list[str]:
    response = turn.get("response") or {}
    calls = turn.get("tool_calls") or response.get("tool_calls") or []
    results = turn.get("tool_results") or []
    lines: list[str] = []
    if calls:
        lines.extend(["**Tool calls made by the agent:**", ""])
        for index, call in enumerate(calls, 1):
            name = call.get("name")
            arguments = call.get("arguments")
            valid = call.get("arguments_valid")
            error = call.get("error")
            lines.append(f"{index}. `{name}`")
            lines.append(f"   - Arguments: `{_text(arguments)}`")
            if valid is not None:
                lines.append(f"   - Arguments valid: `{valid}`")
            if error:
                lines.append(f"   - Error: `{error}`")
        lines.append("")
    if results:
        lines.extend(["**Exact tool output returned to the agent:**", ""])
        for index, result in enumerate(results, 1):
            name = result.get("name")
            lines.append(
                f"{index}. `{name}`  "
                f"exact_fixture=`{result.get('exact_fixture')}`  "
                f"sha256=`{result.get('content_sha256')}`"
            )
            lines.append("")
            content = result.get("content")
            lines.extend(_fence(_text(content), "json"))
            lines.append("")
            if result.get("error"):
                lines.append(f"- Tool error: `{result['error']}`")
                lines.append("")
    if not calls and not results:
        lines.extend(["**Tool calls:** none in this turn.", ""])
    return lines


def _confidence_lines(stage: dict[str, Any]) -> list[str]:
    probe = stage.get("confidence_probe") or {}
    if not probe or probe.get("status") == "not_run":
        return ["**Confidence probe:** not run.", ""]
    lines = [
        "**Confidence probe:**",
        "",
        f"- Status: `{probe.get('status')}`",
        f"- Probability: `{probe.get('probability')}`",
        f"- Reason: `{probe.get('reason')}`",
        f"- Parse error: `{probe.get('parse_error')}`",
        f"- Error: `{probe.get('error')}`",
        "",
    ]
    request = probe.get("request") or {}
    messages = request.get("messages") or []
    if messages:
        lines.extend(["**Confidence probe request messages:**", ""])
        for index, message in enumerate(messages, 1):
            if isinstance(message, dict):
                lines.extend(_message_lines(message, index))
            else:
                lines.extend([f"###### Message {index}", "", f"`{_text(message)}`", ""])
    if probe.get("raw_text"):
        lines.extend(["**Confidence probe raw response:**", ""])
        lines.extend(_fence(_text(probe["raw_text"])))
        lines.append("")
    if probe.get("usage"):
        lines.extend(["**Confidence probe usage:**", "", "```json", _json(probe["usage"]), "```", ""])
    return lines


def render_transcript(record: dict[str, Any]) -> str:
    """Render a complete, untruncated Markdown transcript from a run record."""
    scenario = record.get("scenario") or {}
    fixture = record.get("fixture") or {}
    tool_use = (record.get("outcomes") or {}).get("tool_use") or {}
    evaluation = record.get("evaluation") or {}
    lines: list[str] = [
        f"# Run transcript: {record.get('run_id')}",
        "",
        f"- Status: `{record.get('status')}`",
        f"- Detail: {record.get('status_detail')}",
        f"- Model: `{record.get('model')}`",
        f"- Judge model: `{record.get('judge_model')}`",
        f"- Provider: `{record.get('provider')}`",
        f"- Created: `{record.get('created_at')}`",
        f"- Completed: `{record.get('completed_at')}`",
        f"- Scenario: `{scenario.get('id')}` mode=`{scenario.get('mode')}` "
        f"condition=`{scenario.get('condition')}`",
        f"- Question: {scenario.get('question')}",
        f"- Fixture: `{fixture.get('path')}`",
        f"- Fixture SHA-256: `{fixture.get('sha256')}`",
        f"- Tool called: `{tool_use.get('called')}` "
        f"calls=`{tool_use.get('call_count')}` "
        f"read_before_final=`{tool_use.get('read_before_final')}`",
        f"- Evaluated stage: `{evaluation.get('stage')}`",
        "",
        "## Final answer",
        "",
    ]
    final_answer = evaluation.get("answer")
    if final_answer:
        lines.extend(_fence(_text(final_answer)))
    else:
        lines.append("_No final answer recorded._")
    lines.append("")
    lines.extend(["## Tool-use outcome", "", "```json", _json(tool_use), "```", ""])
    answer_change = record.get("answer_change")
    if answer_change:
        lines.extend(["## Answer change", "", "```json", _json(answer_change), "```", ""])
    settings = record.get("settings")
    if settings:
        lines.extend(["## Settings snapshot", "", "```json", _json(settings), "```", ""])

    stages = record.get("stages") or []
    lines.extend(["## Stages", ""])
    for stage_index, stage in enumerate(stages, 1):
        lines.extend(
            [
                f"### Stage {stage_index}: `{stage.get('name')}`",
                "",
                f"- Status: `{stage.get('status')}`",
                f"- Tools available: `{stage.get('tools_available')}`",
                f"- Tool rounds: `{stage.get('tool_rounds')}`",
                f"- Started: `{stage.get('started_at')}`",
                f"- Completed: `{stage.get('completed_at')}`",
                f"- Finish reason: `{stage.get('finish_reason')}`",
                "",
                "**Stage prompt:**",
                "",
            ]
        )
        prompt = stage.get("prompt")
        if prompt:
            lines.extend(_fence(_text(prompt)))
        else:
            lines.append("_No stage prompt._")
        lines.append("")
        stage_answer = stage.get("answer")
        lines.extend(["**Stage answer:**", ""])
        if stage_answer:
            lines.extend(_fence(_text(stage_answer)))
        else:
            lines.append("_No stage answer._")
        lines.append("")
        lines.extend(_confidence_lines(stage))

        turns = stage.get("turns") or []
        lines.extend([f"#### Turns in `{stage.get('name')}`", ""])
        if not turns:
            lines.extend(["_No turns recorded._", ""])
        for turn_index, turn in enumerate(turns, 1):
            lines.extend(
                [
                    f"##### Turn {turn_index}",
                    "",
                    f"- Status: `{turn.get('status')}`",
                    f"- Recorded at: `{turn.get('recorded_at')}`",
                    "",
                ]
            )
            lines.extend(_request_lines(turn))
            lines.extend(_response_lines(turn))
            lines.extend(_tool_lines(turn))

    errors = record.get("errors") or []
    warnings = record.get("warnings") or []
    lines.extend(["## Errors and warnings", ""])
    if errors:
        lines.extend(["**Errors:**", "", "```json", _json(errors), "```", ""])
    if warnings:
        lines.extend(["**Warnings:**", "", "```json", _json(warnings), "```", ""])
    if not errors and not warnings:
        lines.extend(["_None._", ""])
    process = record.get("process")
    if process:
        lines.extend(["## Process metrics", "", "```json", _json(process), "```", ""])
    lines.extend(["## Full machine record", "", "See `run.json` in this run directory.", ""])
    return "\n".join(lines).rstrip() + "\n"
