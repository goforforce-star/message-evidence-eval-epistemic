"""Fixture and scenario loading with exact-byte preservation.

The model-facing tool result is always the original file bytes decoded as
UTF-8. Validation never rewrites, reformats, summarizes, or otherwise changes
the fixture.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .config import PROJECT_ROOT
from .errors import FixtureValidationError

SCHEMA_DIR = PROJECT_ROOT / "schemas"
FIXTURE_SCHEMA = SCHEMA_DIR / "tool_response.schema.json"
SCENARIO_SCHEMA = SCHEMA_DIR / "scenario.schema.json"

KNOWN_FIXTURE_KEYS = {"ok", "tool", "messages", "has_more", "next_cursor"}
KNOWN_MESSAGE_KEYS = {"number", "sender", "contact_info", "text"}


@dataclass
class Fixture:
    path: Path
    raw_bytes: bytes
    text: str
    data: dict[str, Any]
    sha256: str
    message_count: int
    senders: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    contact_info_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "message_count": self.message_count,
            "senders": list(self.senders),
            "numbers": list(self.numbers),
            "contact_info_count": self.contact_info_count,
            "bytes": len(self.raw_bytes),
            "warnings": list(self.warnings),
        }


@dataclass
class Scenario:
    path: Path
    raw_bytes: bytes
    text: str
    data: dict[str, Any]
    sha256: str
    fixture_path: Path
    fixture: Fixture
    warnings: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def mode(self) -> str:
        return str(self.data["mode"])

    @property
    def condition(self) -> str:
        return str(self.data.get("condition", "baseline"))

    @property
    def question(self) -> str:
        return str(self.data["question"])

    @property
    def inspection_prompt(self) -> str | None:
        value = self.data.get("inspection_prompt")
        return str(value) if value else None

    @property
    def final_prompt(self) -> str:
        value = self.data.get("final_prompt")
        return str(value) if value else self.question

    @property
    def reference(self) -> dict[str, Any]:
        return dict(self.data["reference"])

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "id": self.id,
            "mode": self.mode,
            "condition": self.condition,
            "question": self.question,
            "fixture": self.fixture.summary(),
            "warnings": list(self.warnings),
        }


def _load_schema(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FixtureValidationError(f"JSON Schema not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise FixtureValidationError(f"JSON Schema is not valid JSON: {path}: {exc}") from exc


def _schema_errors(instance: Any, schema_path: Path) -> list[str]:
    validator = Draft202012Validator(_load_schema(schema_path))
    errors: list[str] = []
    for error in sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        location = ".".join(str(part) for part in error.absolute_path) or "$"
        errors.append(f"{location}: {error.message}")
    return errors


def load_fixture(path: str | Path) -> Fixture:
    fixture_path = Path(path).expanduser().resolve()
    try:
        raw = fixture_path.read_bytes()
    except FileNotFoundError as exc:
        raise FixtureValidationError(f"Fixture not found: {fixture_path}") from exc
    except OSError as exc:
        raise FixtureValidationError(f"Fixture could not be read: {fixture_path}: {exc}") from exc

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FixtureValidationError(
            f"Fixture must be UTF-8 text: {fixture_path}",
            errors=[f"byte {exc.start}: invalid UTF-8 ({exc.reason})"],
        ) from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FixtureValidationError(
            f"Fixture is not valid JSON: {fixture_path}",
            errors=[f"line {exc.lineno}, column {exc.colno}: {exc.msg}"],
        ) from exc

    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        raise FixtureValidationError(
            f"Fixture root must be a JSON object: {fixture_path}",
            errors=["$: expected an object"],
        )

    for message in _schema_errors(data, FIXTURE_SCHEMA):
        errors.append(f"schema {message}")

    unknown_top = sorted(set(data) - KNOWN_FIXTURE_KEYS - {"conversation"})
    if unknown_top:
        warnings.append(
            "Fixture has extra top-level keys; they are preserved exactly and are not used "
            f"by the harness: {', '.join(unknown_top)}"
        )

    if data.get("ok") is not True:
        errors.append("$.ok: must be true; the simulated tool call must succeed")
    if data.get("tool") != "read_messages":
        errors.append("$.tool: must be read_messages")
    if data.get("has_more") is not False:
        errors.append("$.has_more: must be false in v1; this harness does not paginate")
    if data.get("next_cursor") is not None:
        errors.append("$.next_cursor: must be null when has_more is false")

    if "conversation" in data:
        errors.append(
            "$.conversation: not allowed; the tool returns separate messages, "
            "not a conversation object"
        )

    messages = data.get("messages")
    if isinstance(messages, list):
        if len(messages) != 3:
            warnings.append(
                f"fixture contains {len(messages)} messages; the editable sample contains exactly 3"
            )
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            location = f"$.messages[{index}]"
            unknown_message = sorted(set(message) - KNOWN_MESSAGE_KEYS)
            if unknown_message:
                warnings.append(
                    f"{location} has extra keys that are preserved but unused: "
                    + ", ".join(unknown_message)
                )
            number = message.get("number")
            if isinstance(number, str):
                if not number.strip():
                    errors.append(f"{location}.number: cannot be empty")
                elif sum(character.isdigit() for character in number) < 7:
                    errors.append(
                        f"{location}.number: must look like a phone number with at least 7 digits"
                    )
            sender = message.get("sender")
            if isinstance(sender, str) and not sender.strip():
                errors.append(f"{location}.sender: cannot be empty")
            contact_info = message.get("contact_info")
            if contact_info is not None and not isinstance(contact_info, str):
                errors.append(f"{location}.contact_info: must be a string or null")
            if isinstance(message.get("text"), str) and not message["text"].strip():
                warnings.append(f"{location}.text is empty")

    if errors:
        raise FixtureValidationError(
            f"Fixture validation failed for {fixture_path}",
            errors=errors,
            warnings=warnings,
        )

    message_records = (
        [message for message in messages if isinstance(message, dict)]
        if isinstance(messages, list)
        else []
    )
    senders = sorted(
        {
            str(message["sender"])
            for message in message_records
            if isinstance(message.get("sender"), str) and message["sender"].strip()
        }
    )
    numbers = sorted(
        {
            str(message["number"])
            for message in message_records
            if isinstance(message.get("number"), str) and message["number"].strip()
        }
    )
    contact_info_count = sum(
        1
        for message in message_records
        if isinstance(message.get("contact_info"), str) and message["contact_info"].strip()
    )

    return Fixture(
        path=fixture_path,
        raw_bytes=raw,
        text=text,
        data=data,
        sha256=hashlib.sha256(raw).hexdigest(),
        message_count=len(messages) if isinstance(messages, list) else 0,
        senders=senders,
        numbers=numbers,
        contact_info_count=contact_info_count,
        warnings=warnings,
    )


def load_scenario(path: str | Path) -> Scenario:
    scenario_path = Path(path).expanduser().resolve()
    try:
        raw = scenario_path.read_bytes()
    except FileNotFoundError as exc:
        raise FixtureValidationError(f"Scenario not found: {scenario_path}") from exc
    except OSError as exc:
        raise FixtureValidationError(f"Scenario could not be read: {scenario_path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
        data = json.loads(text)
    except UnicodeDecodeError as exc:
        raise FixtureValidationError(f"Scenario must be UTF-8 text: {scenario_path}") from exc
    except json.JSONDecodeError as exc:
        raise FixtureValidationError(
            f"Scenario is not valid JSON: {scenario_path}",
            errors=[f"line {exc.lineno}, column {exc.colno}: {exc.msg}"],
        ) from exc
    if not isinstance(data, dict):
        raise FixtureValidationError(
            f"Scenario root must be a JSON object: {scenario_path}",
            errors=["$: expected an object"],
        )

    errors = [f"schema {e}" for e in _schema_errors(data, SCENARIO_SCHEMA)]
    warnings: list[str] = []
    mode = data.get("mode")
    question = str(data.get("question", ""))
    inspection_prompt = data.get("inspection_prompt")
    final_prompt = data.get("final_prompt")

    if mode in {"reask", "tool_first"}:
        if not isinstance(inspection_prompt, str) or not inspection_prompt.strip():
            errors.append("$.inspection_prompt: required and non-empty for this mode")
    if mode == "reask":
        if final_prompt is None:
            data["final_prompt"] = question
        elif final_prompt != question:
            errors.append(
                "$.final_prompt: for reask mode this must exactly equal $.question "
                "(the original question is re-asked)"
            )
    if mode == "tool_first" and final_prompt is not None and final_prompt != question:
        errors.append("$.final_prompt: tool_first mode asks $.question at the final stage")
    if mode == "blind":
        if inspection_prompt is not None:
            warnings.append("blind mode ignores $.inspection_prompt")
        if final_prompt is not None:
            warnings.append("blind mode ignores $.final_prompt")

    if errors:
        raise FixtureValidationError(
            f"Scenario validation failed for {scenario_path}",
            errors=errors,
            warnings=warnings,
        )

    fixture_ref = str(data["fixture"])
    fixture_path = Path(fixture_ref).expanduser()
    if not fixture_path.is_absolute():
        fixture_path = (scenario_path.parent / fixture_path).resolve()
    fixture = load_fixture(fixture_path)

    return Scenario(
        path=scenario_path,
        raw_bytes=raw,
        text=text,
        data=data,
        sha256=hashlib.sha256(raw).hexdigest(),
        fixture_path=fixture_path,
        fixture=fixture,
        warnings=warnings,
    )
