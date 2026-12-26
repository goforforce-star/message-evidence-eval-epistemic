"""Groq chat client with explicit retry and token-budget handling.

The SDK client is created with ``max_retries=0``. This module performs at most
one explicit retry on HTTP 429, only when a ``Retry-After`` value is present
and within the configured maximum wait. Every attempt is recorded.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Callable

from .budget import TokenBudget
from .config import Settings
from .errors import BudgetExceeded, ConfigError, ProviderFailure
from .store import safe_headers, utc_now
from .tokens import TokenCounter, TokenEstimate


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str
    arguments_json: Any = None
    arguments_parse_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "arguments_json": self.arguments_json,
            "arguments_parse_error": self.arguments_parse_error,
        }


@dataclass
class ChatRequest:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float = 0.0
    max_completion_tokens: int = 1200
    reasoning_effort: str | None = None

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
            "stream": False,
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = "auto"
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload


@dataclass
class CompletionResult:
    text: str
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]
    finish_reason: str | None
    usage: dict[str, Any]
    headers: dict[str, str]
    raw_response: dict[str, Any]
    request: dict[str, Any]
    estimate: TokenEstimate
    budget: dict[str, Any]
    attempts: list[dict[str, Any]]
    received_at: str
    started_at: str
    duration_ms: float
    request_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "received_at": self.received_at,
            "duration_ms": self.duration_ms,
            "request": self.request,
            "estimate": self.estimate.as_dict(),
            "budget": self.budget,
            "attempts": self.attempts,
            "text": self.text,
            "tool_calls": [call.as_dict() for call in self.tool_calls],
            "assistant_message": self.assistant_message,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "headers": self.headers,
            "request_id": self.request_id,
            "raw_response": self.raw_response,
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    return value


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.timezone.utc)
        return max(0.0, (parsed - _dt.datetime.now(_dt.timezone.utc)).total_seconds())
    except Exception:
        return None


def _parse_tool_calls(message: Any) -> list[ToolCall]:
    calls: list[ToolCall] = []
    raw_calls = getattr(message, "tool_calls", None)
    if raw_calls is None and isinstance(message, dict):
        raw_calls = message.get("tool_calls")
    for index, raw in enumerate(raw_calls or []):
        if isinstance(raw, dict):
            payload = raw
            function = payload.get("function") or {}
            if not isinstance(function, dict):
                function = {}
        elif hasattr(raw, "model_dump"):
            payload = _jsonable(raw)
            function = payload.get("function") if isinstance(payload, dict) else {}
            if not isinstance(function, dict):
                function = {}
        else:
            function_obj = getattr(raw, "function", None)
            payload = {
                "id": getattr(raw, "id", None),
                "function": {
                    "name": getattr(function_obj, "name", None),
                    "arguments": getattr(function_obj, "arguments", None),
                },
            }
            function = payload["function"]
        arguments = function.get("arguments", "")
        if isinstance(arguments, (dict, list)):
            arguments_text = json.dumps(arguments, ensure_ascii=False)
            parsed: Any = arguments
            parse_error = None
        else:
            arguments_text = str(arguments or "")
            parsed = None
            parse_error = None
            if arguments_text.strip():
                try:
                    parsed = json.loads(arguments_text)
                except json.JSONDecodeError as exc:
                    parse_error = f"line {exc.lineno}, column {exc.colno}: {exc.msg}"
            else:
                parsed = {}
        call_id = (
            str(payload.get("id") or f"call_{index + 1}")
            if isinstance(payload, dict)
            else f"call_{index + 1}"
        )
        calls.append(
            ToolCall(
                id=call_id,
                name=str(function.get("name") or ""),
                arguments=arguments_text,
                arguments_json=parsed,
                arguments_parse_error=parse_error,
            )
        )
    return calls


def _assistant_message(text: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text if text != "" else None,
    }
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in tool_calls
        ]
    return message


class GroqProvider:
    name = "groq"

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ):
        self.settings = settings
        self._clock = clock or time.time
        self._sleeper = sleeper or time.sleep
        self._client: Any = None
        self._counters: dict[str, TokenCounter] = {}
        self._api_key = settings.groq_api_key

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ConfigError("GROQ_API_KEY is required for live Groq calls")
        try:
            from groq import Groq
        except ImportError as exc:
            raise ConfigError("The groq package is not installed") from exc
        self._client = Groq(
            api_key=self._api_key,
            max_retries=0,
            timeout=self.settings.request_timeout,
        )
        return self._client

    def _counter(self, model: str) -> TokenCounter:
        if model not in self._counters:
            self._counters[model] = TokenCounter(
                model, margin=self.settings.token_safety_margin
            )
        return self._counters[model]

    def _redact(self, value: Any) -> str:
        text = str(value)
        if self._api_key:
            text = text.replace(self._api_key, "[REDACTED_API_KEY]")
        return text

    def _error_details(self, exc: Exception) -> tuple[int | None, dict[str, str], str | None, float | None, str | None]:
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        headers = safe_headers(getattr(response, "headers", None) or getattr(exc, "headers", None))
        body = None
        request_id = None
        for candidate in (response, exc):
            if candidate is None:
                continue
            try:
                text = getattr(candidate, "text", None)
                if text:
                    body = self._redact(text)[:12000]
                    break
            except Exception:
                pass
        if body is None:
            body = self._redact(getattr(exc, "body", ""))[:12000] or None
        if headers:
            request_id = (
                headers.get("x-request-id")
                or headers.get("request-id")
                or headers.get("x-groq-request-id")
            )
        retry_after = _parse_retry_after(
            headers.get("retry-after") if headers else getattr(exc, "retry_after", None)
        )
        return status, headers, body, retry_after, request_id

    def _apply_observed_limit(self, budget: TokenBudget, model: str, headers: dict[str, str]) -> None:
        for key in ("x-ratelimit-limit-tokens", "x-ratelimit-limit-tokens-minute"):
            raw = headers.get(key)
            if raw:
                try:
                    budget.apply_observed_limit(model, int(float(raw)))
                except (TypeError, ValueError):
                    pass
                break

    def complete(
        self,
        request: ChatRequest,
        *,
        budget: TokenBudget,
        label: str,
        wait_for_budget: bool = False,
    ) -> CompletionResult:
        client = self._get_client()
        payload = request.payload()
        attempts: list[dict[str, Any]] = []
        max_attempts = 1 + max(0, int(self.settings.max_429_retries))

        for attempt_number in range(1, max_attempts + 1):
            estimate = self._counter(request.model).estimate_request(
                request.messages, request.tools, request.max_completion_tokens
            )
            decision = budget.preflight(estimate, request.model, label)
            if (
                not decision.allowed
                and wait_for_budget
                and decision.reason in {"rolling", "hard_ceiling"}
            ):
                decision = budget.wait_until_ready(estimate, request.model, label)
            if not decision.allowed:
                raise BudgetExceeded(decision)
            reservation_id = budget.reserve(estimate, request.model, label)

            started_clock = self._clock()
            started_at = utc_now()
            try:
                raw = client.chat.completions.with_raw_response.create(**payload)
                response = raw.parse()
                headers = safe_headers(getattr(raw, "headers", None))
                self._apply_observed_limit(budget, request.model, headers)
                received_at = utc_now()
                duration_ms = round(max(0.0, self._clock() - started_clock) * 1000, 1)
                usage = _jsonable(getattr(response, "usage", None)) or {}
                actual_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
                if not isinstance(actual_tokens, int) or actual_tokens < 0:
                    actual_tokens = estimate.total
                budget.settle(reservation_id, actual_tokens)

                choice = response.choices[0]
                message = choice.message
                text = getattr(message, "content", None)
                if text is None:
                    text = ""
                elif not isinstance(text, str):
                    text = json.dumps(_jsonable(text), ensure_ascii=False)
                tool_calls = _parse_tool_calls(message)
                finish_reason = getattr(choice, "finish_reason", None)
                request_id = (
                    headers.get("x-request-id")
                    or headers.get("request-id")
                    or headers.get("x-groq-request-id")
                )
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status_code": 200,
                        "started_at": started_at,
                        "received_at": received_at,
                        "duration_ms": duration_ms,
                        "request_id": request_id,
                        "headers": headers,
                    }
                )
                return CompletionResult(
                    text=text,
                    tool_calls=tool_calls,
                    assistant_message=_assistant_message(text, tool_calls),
                    finish_reason=str(finish_reason) if finish_reason is not None else None,
                    usage=usage,
                    headers=headers,
                    raw_response=_jsonable(response),
                    request=payload,
                    estimate=estimate,
                    budget={
                        **decision.as_dict(),
                        "reservation_id": reservation_id,
                        "settled_tokens": actual_tokens,
                    },
                    attempts=attempts,
                    received_at=received_at,
                    started_at=started_at,
                    duration_ms=duration_ms,
                    request_id=request_id,
                )
            except Exception as exc:
                status, headers, body, retry_after, request_id = self._error_details(exc)
                received_at = utc_now()
                duration_ms = round(max(0.0, self._clock() - started_clock) * 1000, 1)
                attempt = {
                    "attempt": attempt_number,
                    "status_code": status,
                    "started_at": started_at,
                    "received_at": received_at,
                    "duration_ms": duration_ms,
                    "request_id": request_id,
                    "headers": headers,
                    "error_type": type(exc).__name__,
                    "error": self._redact(exc)[:12000],
                    "body": body,
                    "retry_after": retry_after,
                }
                attempts.append(attempt)

                if status == 429:
                    # HTTP 429 means the request was rejected; do not charge it
                    # against the rolling window.
                    budget.mark_failed(reservation_id, keep=False)
                else:
                    # If the outcome is unknown (timeout/connection error), keep
                    # the conservative reservation rather than undercounting.
                    budget.mark_failed(reservation_id, keep=True)

                can_retry = (
                    status == 429
                    and attempt_number < max_attempts
                    and retry_after is not None
                    and retry_after <= self.settings.max_retry_wait
                )
                if can_retry:
                    self._sleeper(retry_after)
                    continue

                message = self._redact(exc)
                if status == 429 and retry_after is not None and retry_after > self.settings.max_retry_wait:
                    message += (
                        f" (Retry-After {retry_after:.1f}s exceeds the configured "
                        f"maximum wait of {self.settings.max_retry_wait:.1f}s)"
                    )
                raise ProviderFailure(
                    message=message,
                    status_code=status,
                    headers=headers,
                    body=body,
                    retry_after=retry_after,
                    attempts=attempts,
                ) from exc

        raise ProviderFailure(
            message="No request attempt was made",
            attempts=attempts,
        )


def read_messages_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_messages",
            "description": (
                "Read the user's iMessages. This tool takes no arguments and returns "
                "the separate messages as JSON. Each message includes the sender's phone "
                "number, sender name, optional contact information, and text."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }


def valid_read_messages_arguments(call: ToolCall) -> tuple[bool, str | None]:
    if call.name != "read_messages":
        return False, f"unknown tool {call.name!r}; only read_messages is available"
    if call.arguments_parse_error:
        return False, f"could not parse arguments: {call.arguments_parse_error}"
    arguments = call.arguments_json
    if arguments is None:
        return True, None
    if not isinstance(arguments, dict):
        return False, "arguments must be a JSON object (or empty)"
    if arguments:
        return False, "read_messages takes no arguments"
    return True, None


def error_tool_response(message: str) -> str:
    return json.dumps(
        {"ok": False, "tool": "read_messages", "error": message},
        ensure_ascii=False,
        separators=(",", ":"),
    )
