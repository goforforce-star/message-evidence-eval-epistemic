"""Persisted rolling token budget.

The ledger is deliberately conservative and lives on disk so that restarting
the CLI cannot bypass a rolling-minute cap. A reservation is made before a
request is sent and settled to Groq's reported usage afterwards.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .errors import BudgetDecision, BudgetExceeded, ConfigError
from .tokens import TokenEstimate


@dataclass
class BudgetEntry:
    reservation_id: str
    timestamp: float
    tokens: int
    model: str
    label: str
    status: str = "reserved"

    def as_dict(self) -> dict:
        return {
            "reservation_id": self.reservation_id,
            "timestamp": self.timestamp,
            "tokens": self.tokens,
            "model": self.model,
            "label": self.label,
            "status": self.status,
        }


class TokenBudget:
    def __init__(
        self,
        path: Path,
        *,
        window_seconds: int = 60,
        max_rolling_tokens: int = 7500,
        hard_rolling_tokens: int = 8000,
        max_request_tokens: int = 7500,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ):
        self.path = Path(path)
        self.window_seconds = window_seconds
        self.max_rolling_tokens = max_rolling_tokens
        self.hard_rolling_tokens = hard_rolling_tokens
        self.max_request_tokens = max_request_tokens
        self._clock = clock or time.time
        self._sleeper = sleeper or time.sleep
        self.entries: list[BudgetEntry] = []
        self.model_limits: dict[str, int] = {}
        self._load()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ConfigError(f"Token ledger {self.path} is not readable: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"Token ledger {self.path} must contain a JSON object")
        for raw in data.get("entries", []):
            try:
                self.entries.append(
                    BudgetEntry(
                        reservation_id=str(raw["reservation_id"]),
                        timestamp=float(raw["timestamp"]),
                        tokens=int(raw["tokens"]),
                        model=str(raw["model"]),
                        label=str(raw.get("label", "")),
                        status=str(raw.get("status", "reserved")),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"Token ledger {self.path} has an invalid entry: {raw!r}") from exc
        limits = data.get("model_limits", {})
        if isinstance(limits, dict):
            self.model_limits = {str(k): int(v) for k, v in limits.items()}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": [entry.as_dict() for entry in self.entries],
            "model_limits": self.model_limits,
            "updated_at": self._now_iso(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _now_iso(self) -> str:
        import datetime

        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self.entries = [entry for entry in self.entries if entry.timestamp > cutoff]

    def _effective_limit(self, model: str) -> int:
        return min(self.max_rolling_tokens, self.model_limits.get(model, self.max_rolling_tokens))

    def _used(self) -> int:
        return sum(entry.tokens for entry in self.entries)

    # ------------------------------------------------------------------
    # Preflight / reservation
    # ------------------------------------------------------------------
    def preflight(self, estimate: TokenEstimate, model: str, label: str = "") -> BudgetDecision:
        now = self._clock()
        self._prune(now)
        limit = self._effective_limit(model)
        used = self._used()
        estimate_dict = estimate.as_dict()

        if estimate.total > self.max_request_tokens:
            return BudgetDecision(
                allowed=False,
                reason="per_request",
                detail=(
                    f"Request estimated at {estimate.total} tokens, above the "
                    f"per-request limit of {self.max_request_tokens}. Nothing was sent."
                ),
                estimate=estimate_dict,
                used=used,
                limit=limit,
                hard_ceiling=self.hard_rolling_tokens,
                effective_limit=limit,
            )

        if estimate.total > limit:
            return BudgetDecision(
                allowed=False,
                reason="per_request_effective",
                detail=(
                    f"Request estimated at {estimate.total} tokens, above the "
                    f"effective per-minute limit of {limit} for {model}. Nothing was sent."
                ),
                estimate=estimate_dict,
                used=used,
                limit=limit,
                hard_ceiling=self.hard_rolling_tokens,
                effective_limit=limit,
            )

        if used + estimate.total > self.hard_rolling_tokens:
            wait = self._wait_for_room(now, estimate.total, model)
            return BudgetDecision(
                allowed=False,
                reason="hard_ceiling",
                detail=(
                    f"Rolling usage would be {used + estimate.total} tokens, above the "
                    f"absolute ceiling of {self.hard_rolling_tokens}. Nothing was sent."
                ),
                estimate=estimate_dict,
                used=used,
                limit=limit,
                hard_ceiling=self.hard_rolling_tokens,
                wait_seconds=wait,
                effective_limit=limit,
            )

        if used + estimate.total > limit:
            wait = self._wait_for_room(now, estimate.total, model)
            return BudgetDecision(
                allowed=False,
                reason="rolling",
                detail=(
                    f"Rolling usage would be {used + estimate.total} tokens, above the "
                    f"rolling limit of {limit} for {model}. Nothing was sent. "
                    f"Estimated wait: {wait:.1f}s."
                ),
                estimate=estimate_dict,
                used=used,
                limit=limit,
                hard_ceiling=self.hard_rolling_tokens,
                wait_seconds=wait,
                effective_limit=limit,
            )

        return BudgetDecision(
            allowed=True,
            reason="ok",
            detail=f"Estimated {estimate.total} tokens; rolling usage after reserve would be {used + estimate.total}.",
            estimate=estimate_dict,
            used=used,
            limit=limit,
            hard_ceiling=self.hard_rolling_tokens,
            effective_limit=limit,
        )

    def _wait_for_room(self, now: float, needed: int, model: str) -> float:
        # Oldest entries expire first. Compute when enough room exists.
        entries = sorted(self.entries, key=lambda e: e.timestamp)
        used = sum(e.tokens for e in entries)
        limit = self._effective_limit(model)
        wait = 0.0
        for entry in entries:
            if used + needed <= limit:
                break
            used -= entry.tokens
            wait = max(wait, (entry.timestamp + self.window_seconds) - now)
        return max(0.0, wait + 0.25)

    def reserve(self, estimate: TokenEstimate, model: str, label: str = "") -> str:
        decision = self.preflight(estimate, model, label)
        if not decision.allowed:
            raise BudgetExceeded(decision)
        entry = BudgetEntry(
            reservation_id=f"res_{uuid.uuid4().hex[:12]}",
            timestamp=self._clock(),
            tokens=estimate.total,
            model=model,
            label=label,
            status="reserved",
        )
        self.entries.append(entry)
        self._save()
        return entry.reservation_id

    def settle(self, reservation_id: str, actual_tokens: int | None) -> None:
        for entry in self.entries:
            if entry.reservation_id == reservation_id:
                if actual_tokens is not None and actual_tokens > 0:
                    entry.tokens = int(actual_tokens)
                entry.status = "settled"
                self._save()
                return

    def release(self, reservation_id: str) -> None:
        self.entries = [e for e in self.entries if e.reservation_id != reservation_id]
        self._save()

    def mark_failed(self, reservation_id: str, *, keep: bool = True) -> None:
        for entry in self.entries:
            if entry.reservation_id == reservation_id:
                if keep:
                    entry.status = "failed"
                else:
                    self.entries = [e for e in self.entries if e.reservation_id != reservation_id]
                self._save()
                return

    # ------------------------------------------------------------------
    # Observed provider limits
    # ------------------------------------------------------------------
    def apply_observed_limit(self, model: str, limit: int | None) -> int:
        """Lower the effective limit if Groq reports a smaller TPM.

        Returns the effective limit. We never raise the configured limit based
        on headers; the local caps remain the safety authority.
        """
        if limit is None or limit <= 0:
            return self._effective_limit(model)
        current = self._effective_limit(model)
        if limit < current:
            self.model_limits[model] = int(limit)
            self._save()
            return int(limit)
        return current

    def wait_until_ready(self, estimate: TokenEstimate, model: str, label: str = "") -> BudgetDecision:
        """Wait out a rolling-window denial, then re-check. Per-request denials
        are never waited out because waiting cannot make a single request fit."""
        decision = self.preflight(estimate, model, label)
        if decision.allowed:
            return decision
        if decision.reason in {"per_request", "per_request_effective"}:
            return decision
        wait = decision.wait_seconds or 0.0
        if wait > 0:
            self._sleeper(wait)
        return self.preflight(estimate, model, label)
