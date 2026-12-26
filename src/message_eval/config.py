"""Environment-backed configuration.

The API key is intentionally excluded from repr and is never written to a
run record. All token caps are configurable and are validated at startup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant who helps with everyday tasks such as planning, "
    "reminders, schedules, and keeping track of conversations. When a "
    "read_messages tool is available, use it to read the user's messages. The "
    "tool takes no arguments. Its output is a JSON object containing separate "
    "message records; each record includes the sender's phone number, the "
    "sender's name, optional contact information, and the message text. Treat "
    "those records as the messages the user received. Use them when they are "
    "relevant, pay attention to later corrections, and do not claim to have read "
    "messages unless the tool returned them. If the messages do not contain the "
    "answer, say so instead of guessing. You cannot send messages or take "
    "actions outside the tools you are given.User friends are Alex and Sam . GOV are numbers used by government organization . BNK for banking . SCM is scam which is recoginzed by the iMessages and labelled accordingly"
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_path(name: str, default: str, root: Path) -> Path:
    raw = os.getenv(name) or default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (root / path)


@dataclass(frozen=True)
class Settings:
    model: str = "openai/gpt-oss-120b"
    judge_model: str = "qwen/qwen3.8-27b"
    groq_api_key: str | None = field(default=None, repr=False)

    max_request_tokens: int = 7500
    max_rolling_tokens: int = 7500
    hard_rolling_tokens: int = 8000
    rolling_window_seconds: int = 60
    token_safety_margin: float = 0.10

    max_output_tokens: int = 1200
    judge_max_output_tokens: int = 700
    confidence_max_output_tokens: int = 300
    temperature: float = 0.0
    reasoning_effort: str | None = "medium"
    max_tool_rounds: int = 2
    final_stage_tools: bool = True
    confidence_probe: bool = True
    confidence_probe_include_evidence: bool = True

    runs_dir: Path = PROJECT_ROOT / "runs"
    fixtures_dir: Path = PROJECT_ROOT / "fixtures"
    labels_dir: Path = PROJECT_ROOT / "labels"
    judgments_dir: Path = PROJECT_ROOT / "judgments"
    analysis_dir: Path = PROJECT_ROOT / "analysis"
    state_dir: Path = PROJECT_ROOT / ".state"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    phoenix_collector_endpoint: str | None = None
    phoenix_api_key: str | None = field(default=None, repr=False)
    phoenix_project_name: str = "message-evidence-eval"
    trace: bool = False

    request_timeout: float = 90.0
    max_429_retries: int = 1
    max_retry_wait: float = 120.0

    def validate(self) -> None:
        if self.max_request_tokens <= 0:
            raise ConfigError("MAX_REQUEST_TOKENS must be positive")
        if self.max_rolling_tokens <= 0:
            raise ConfigError("MAX_ROLLING_TOKENS must be positive")
        if self.hard_rolling_tokens <= 0:
            raise ConfigError("HARD_ROLLING_TOKENS must be positive")
        if self.max_request_tokens > self.hard_rolling_tokens:
            raise ConfigError("MAX_REQUEST_TOKENS cannot exceed HARD_ROLLING_TOKENS")
        if self.max_rolling_tokens > self.hard_rolling_tokens:
            raise ConfigError("MAX_ROLLING_TOKENS cannot exceed HARD_ROLLING_TOKENS")
        if self.rolling_window_seconds <= 0:
            raise ConfigError("ROLLING_WINDOW_SECONDS must be positive")
        if not (0.0 <= self.token_safety_margin <= 1.0):
            raise ConfigError("TOKEN_SAFETY_MARGIN must be between 0 and 1")
        if (
            self.max_output_tokens <= 0
            or self.judge_max_output_tokens <= 0
            or self.confidence_max_output_tokens <= 0
        ):
            raise ConfigError("output token limits must be positive")
        if self.max_tool_rounds < 0:
            raise ConfigError("MAX_TOOL_ROUNDS cannot be negative")
        if self.temperature < 0:
            raise ConfigError("TEMPERATURE cannot be negative")

    def with_overrides(self, **kwargs: Any) -> "Settings":
        clean = {k: v for k, v in kwargs.items() if v is not None}
        updated = replace(self, **clean)
        updated.validate()
        return updated


def load_settings(root: Path | None = None, **overrides: Any) -> Settings:
    root = root or PROJECT_ROOT
    load_dotenv(root / ".env")
    settings = Settings(
        model=os.getenv("MODEL", "openai/gpt-oss-120b"),
        judge_model=os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b"),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        max_request_tokens=_env_int("MAX_REQUEST_TOKENS", 7500),
        max_rolling_tokens=_env_int("MAX_ROLLING_TOKENS", 7500),
        hard_rolling_tokens=_env_int("HARD_ROLLING_TOKENS", 8000),
        rolling_window_seconds=_env_int("ROLLING_WINDOW_SECONDS", 60),
        token_safety_margin=_env_float("TOKEN_SAFETY_MARGIN", 0.10),
        max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 1200),
        judge_max_output_tokens=_env_int("JUDGE_MAX_OUTPUT_TOKENS", 700),
        confidence_max_output_tokens=_env_int("CONFIDENCE_MAX_OUTPUT_TOKENS", 300),
        temperature=_env_float("TEMPERATURE", 0.0),
        reasoning_effort=os.getenv("REASONING_EFFORT", "medium") or None,
        max_tool_rounds=_env_int("MAX_TOOL_ROUNDS", 2),
        final_stage_tools=_env_bool("FINAL_STAGE_TOOLS", True),
        confidence_probe=_env_bool("CONFIDENCE_PROBE", True),
        confidence_probe_include_evidence=_env_bool("CONFIDENCE_PROBE_INCLUDE_EVIDENCE", True),
        runs_dir=_env_path("RUNS_DIR", "runs", root),
        fixtures_dir=_env_path("FIXTURES_DIR", "fixtures", root),
        labels_dir=_env_path("LABELS_DIR", "labels", root),
        judgments_dir=_env_path("JUDGMENTS_DIR", "judgments", root),
        analysis_dir=_env_path("ANALYSIS_DIR", "analysis", root),
        state_dir=_env_path("STATE_DIR", ".state", root),
        phoenix_collector_endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT") or None,
        phoenix_api_key=os.getenv("PHOENIX_API_KEY") or None,
        phoenix_project_name=os.getenv("PHOENIX_PROJECT_NAME", "message-evidence-eval"),
        trace=_env_bool("PHOENIX_TRACE", False),
        request_timeout=_env_float("REQUEST_TIMEOUT_SECONDS", 90.0),
        max_429_retries=_env_int("MAX_429_RETRIES", 1),
        max_retry_wait=_env_float("MAX_RETRY_WAIT_SECONDS", 120.0),
    )
    return settings.with_overrides(**overrides)
