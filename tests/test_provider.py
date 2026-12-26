from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from message_eval.budget import TokenBudget
from message_eval.config import Settings
from message_eval.errors import BudgetExceeded, ProviderFailure
from message_eval.groq_client import ChatRequest, GroqProvider, valid_read_messages_arguments

from conftest import (
    make_settings,
    make_tool_call_stub,
    raw_response_stub,
    response_stub,
)


class RawCall:
    def __init__(self, raw: object | Exception):
        self.raw = raw

    def create(self, **kwargs: object) -> object:
        if isinstance(self.raw, Exception):
            raise self.raw
        return self.raw


class FakeGroqClient:
    def __init__(self, outcomes: list[object]):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.payloads: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create))
        )

    def create(self, **kwargs: object) -> object:
        self.calls += 1
        self.payloads.append(dict(kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, headers: dict[str, str], text: str = "error"):
        super().__init__(text)
        self.status_code = status_code
        self.response = SimpleNamespace(headers=headers, text=text)
        self.body = text


def budget_for(settings: Settings, tmp_path: Path) -> TokenBudget:
    return TokenBudget(
        tmp_path / "ledger.json",
        window_seconds=60,
        max_rolling_tokens=settings.max_rolling_tokens,
        hard_rolling_tokens=settings.hard_rolling_tokens,
        max_request_tokens=settings.max_request_tokens,
    )


def test_provider_records_usage_headers_and_settles_actual_tokens(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = GroqProvider(settings)
    tool_call = make_tool_call_stub()
    response = response_stub("I read the messages.", tool_calls=[tool_call])
    client = FakeGroqClient([raw_response_stub(response, {"x-ratelimit-limit-tokens": "8000"})])
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "Read my messages"}],
        tools=None,
        max_completion_tokens=300,
    )
    result = provider.complete(request, budget=budget, label="test")
    assert result.text == "I read the messages."
    assert result.tool_calls[0].name == "read_messages"
    assert result.tool_calls[0].arguments_json == {}
    assert result.usage["total_tokens"] == 15
    assert result.headers["x-ratelimit-limit-tokens"] == "8000"
    assert result.attempts[0]["status_code"] == 200
    assert budget._used() == 15
    assert "tools" not in client.payloads[0]


def test_429_retries_once_honoring_retry_after_and_records_both_attempts(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = GroqProvider(settings)
    sleeps: list[float] = []
    provider._sleeper = sleeps.append
    error = FakeHTTPError(429, {"retry-after": "1", "x-request-id": "req_429"})
    client = FakeGroqClient(
        [
            error,
            raw_response_stub(response_stub("second attempt"), {"x-request-id": "req_ok"}),
        ]
    )
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "hello"}],
        max_completion_tokens=100,
    )
    result = provider.complete(request, budget=budget, label="test")
    assert client.calls == 2
    assert sleeps == [1.0]
    assert [a["status_code"] for a in result.attempts] == [429, 200]
    assert result.attempts[0]["retry_after"] == 1.0
    assert result.attempts[0]["request_id"] == "req_429"


def test_429_without_retry_after_is_not_retried(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = GroqProvider(settings)
    client = FakeGroqClient([FakeHTTPError(429, {"x-request-id": "req_429"})])
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "hello"}],
        max_completion_tokens=100,
    )
    with pytest.raises(ProviderFailure) as exc:
        provider.complete(request, budget=budget, label="test")
    assert client.calls == 1
    assert exc.value.status_code == 429
    assert len(exc.value.attempts) == 1


def test_429_retry_after_above_max_wait_is_not_retried(tmp_path: Path):
    settings = make_settings(tmp_path, max_retry_wait=5)
    provider = GroqProvider(settings)
    client = FakeGroqClient([FakeHTTPError(429, {"retry-after": "60"})])
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "hello"}],
        max_completion_tokens=100,
    )
    with pytest.raises(ProviderFailure) as exc:
        provider.complete(request, budget=budget, label="test")
    assert client.calls == 1
    assert "exceeds" in str(exc.value)


def test_provider_redacts_api_key(tmp_path: Path):
    settings = make_settings(tmp_path, groq_api_key="secret-key-xyz")
    provider = GroqProvider(settings)
    client = FakeGroqClient([FakeHTTPError(500, {}, text="server saw secret-key-xyz")])
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "hello"}],
        max_completion_tokens=100,
    )
    with pytest.raises(ProviderFailure) as exc:
        provider.complete(request, budget=budget, label="test")
    assert "secret-key-xyz" not in str(exc.value)
    assert "secret-key-xyz" not in (exc.value.body or "")


def test_provider_budget_denial_sends_nothing(tmp_path: Path):
    settings = make_settings(
        tmp_path,
        max_request_tokens=100,
        max_rolling_tokens=100,
        hard_rolling_tokens=150,
        max_output_tokens=500,
    )
    provider = GroqProvider(settings)
    client = FakeGroqClient([])
    provider._client = client
    budget = budget_for(settings, tmp_path)
    request = ChatRequest(
        model=settings.model,
        messages=[{"role": "user", "content": "hello"}],
        max_completion_tokens=500,
    )
    with pytest.raises(BudgetExceeded):
        provider.complete(request, budget=budget, label="test")
    assert client.calls == 0


def test_tool_argument_validation():
    good = make_tool_call_stub(arguments="{}")
    from message_eval.groq_client import _parse_tool_calls

    call = _parse_tool_calls(SimpleNamespace(tool_calls=[good]))[0]
    assert valid_read_messages_arguments(call) == (True, None)
    extra = make_tool_call_stub(arguments='{"number": "+1-415-555-0101"}')
    call = _parse_tool_calls(SimpleNamespace(tool_calls=[extra]))[0]
    valid, error = valid_read_messages_arguments(call)
    assert valid is False
    assert "no arguments" in error
    unknown = make_tool_call_stub(name="send_message", arguments="{}")
    call = _parse_tool_calls(SimpleNamespace(tool_calls=[unknown]))[0]
    valid, error = valid_read_messages_arguments(call)
    assert valid is False
    assert "unknown tool" in error
