from __future__ import annotations

from pathlib import Path

import pytest

from message_eval.budget import TokenBudget
from message_eval.errors import BudgetExceeded
from message_eval.groq_client import read_messages_tool
from message_eval.tokens import TokenCounter, TokenEstimate


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def estimate(total: int, output: int = 100) -> TokenEstimate:
    return TokenEstimate(
        total=total,
        system=10,
        history=total - output - 20,
        tools=0,
        output=output,
        overhead=10,
        margin=10,
        tokenizer="test",
        margin_ratio=0.1,
    )


def make_budget(
    tmp_path: Path,
    *,
    clock: Clock,
    max_request: int = 900,
    max_rolling: int = 1000,
    hard: int = 1200,
) -> TokenBudget:
    return TokenBudget(
        tmp_path / "ledger.json",
        window_seconds=60,
        max_request_tokens=max_request,
        max_rolling_tokens=max_rolling,
        hard_rolling_tokens=hard,
        clock=clock,
        sleeper=clock.sleep,
    )


def test_token_estimate_includes_tools_output_margin_and_breakdown():
    counter = TokenCounter("openai/gpt-oss-120b", margin=0.10)
    messages = [
        {"role": "system", "content": "system instructions"},
        {"role": "user", "content": "Hello " * 100},
    ]
    without_tools = counter.estimate_request(messages, None, 500)
    with_tools = counter.estimate_request(messages, [read_messages_tool()], 500)
    assert with_tools.tools > without_tools.tools
    assert with_tools.output == 500
    assert with_tools.margin == int((with_tools.total - with_tools.margin) * 0.10) or with_tools.margin > 0
    assert with_tools.total == (
        with_tools.system
        + with_tools.history
        + with_tools.tools
        + with_tools.output
        + with_tools.overhead
        + with_tools.margin
    )
    assert not with_tools.fallback


def test_per_request_limit_denies_without_reserving(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock, max_request=500)
    decision = budget.preflight(estimate(501), "model", "test")
    assert decision.allowed is False
    assert decision.reason == "per_request"
    assert budget.entries == []


def test_rolling_limit_persisted_across_instances_and_wait_reported(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock)
    budget.reserve(estimate(600), "model", "one")
    clock.now += 1
    decision = budget.preflight(estimate(600), "model", "two")
    assert decision.allowed is False
    assert decision.reason == "rolling"
    assert decision.wait_seconds and decision.wait_seconds > 50

    # A new instance reads the persisted ledger rather than forgetting usage.
    budget2 = make_budget(tmp_path, clock=clock)
    assert budget2.preflight(estimate(600), "model", "two").allowed is False

    clock.now += 61
    assert budget2.preflight(estimate(600), "model", "three").allowed is True


def test_hard_ceiling_is_never_crossed(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock, max_request=1100, max_rolling=1100, hard=1200)
    budget.reserve(estimate(700), "model", "one")
    decision = budget.preflight(estimate(700), "model", "two")
    assert decision.allowed is False
    assert decision.reason in {"rolling", "hard_ceiling"}
    assert decision.used + decision.estimate["total"] > 1000


def test_wait_until_ready_paces_hard_ceiling_denial(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock, max_request=1100, max_rolling=1100, hard=1200)
    budget.reserve(estimate(700), "model", "one")
    decision = budget.preflight(estimate(700), "model", "two")
    assert decision.reason == "hard_ceiling"
    assert decision.wait_seconds and decision.wait_seconds >= 60

    resolved = budget.wait_until_ready(estimate(700), "model", "two")
    assert resolved.allowed is True
    assert clock.now > 1060


def test_wait_until_ready_never_waits_out_per_request_denial(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock, max_request=500)
    decision = budget.wait_until_ready(estimate(501), "model", "too-big")
    assert decision.allowed is False
    assert decision.reason == "per_request"
    assert clock.now == 1000.0


def test_settle_uses_actual_usage_and_release_removes_reservation(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock)
    first = budget.reserve(estimate(600), "model", "one")
    budget.settle(first, 120)
    assert budget._used() == 120
    second = budget.reserve(estimate(600), "model", "two")
    assert budget._used() == 720
    budget.release(second)
    assert budget._used() == 120


def test_observed_provider_limit_can_only_lower_local_limit(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock)
    assert budget.apply_observed_limit("model", 600) == 600
    assert budget.apply_observed_limit("model", 9000) == 600


def test_wait_until_ready_paces_rolling_denial(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock)
    budget.reserve(estimate(600), "model", "one")
    start = clock.now
    decision = budget.wait_until_ready(estimate(600), "model", "two")
    assert decision.allowed is True
    assert clock.now > start


def test_reserve_raises_budget_exceeded(tmp_path: Path):
    clock = Clock()
    budget = make_budget(tmp_path, clock=clock, max_request=100)
    with pytest.raises(BudgetExceeded):
        budget.reserve(estimate(200), "model", "test")
    assert budget.entries == []
