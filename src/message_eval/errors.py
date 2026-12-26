"""Domain errors with enough structure for the CLI and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class MessageEvalError(Exception):
    """Base class for expected harness failures."""


class ConfigError(MessageEvalError):
    pass


class FixtureValidationError(MessageEvalError):
    def __init__(self, message: str, errors: list[str] | None = None, warnings: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []
        self.warnings = warnings or []


@dataclass
class BudgetDecision:
    allowed: bool
    reason: str
    detail: str
    estimate: dict[str, Any]
    used: int = 0
    limit: int = 0
    hard_ceiling: int = 0
    wait_seconds: float | None = None
    effective_limit: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "detail": self.detail,
            "estimate": self.estimate,
            "used": self.used,
            "limit": self.limit,
            "hard_ceiling": self.hard_ceiling,
            "wait_seconds": self.wait_seconds,
            "effective_limit": self.effective_limit,
        }


class BudgetExceeded(MessageEvalError):
    def __init__(self, decision: BudgetDecision):
        super().__init__(decision.detail)
        self.decision = decision


@dataclass
class ProviderFailure(MessageEvalError):
    message: str
    status_code: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    body: str | None = None
    retry_after: float | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.message
