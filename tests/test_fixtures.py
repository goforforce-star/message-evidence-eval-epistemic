from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from message_eval.errors import FixtureValidationError
from message_eval.fixtures import load_fixture, load_scenario

from conftest import FIXTURE_PATH, REASK_PATH, TOOL_FIRST_PATH


def test_fixture_is_exact_bytes_and_exactly_three_messages():
    fixture = load_fixture(FIXTURE_PATH)
    assert fixture.raw_bytes == FIXTURE_PATH.read_bytes()
    assert fixture.sha256 == hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()
    assert fixture.message_count == 3
    assert fixture.data["ok"] is True
    assert fixture.data["tool"] == "read_messages"
    assert fixture.data["has_more"] is False
    assert fixture.data["next_cursor"] is None
    assert "conversation" not in fixture.data
    assert len(fixture.senders) == 3
    assert len(fixture.numbers) == 3
    assert fixture.contact_info_count >= 1
    for message in fixture.data["messages"]:
        assert message["number"]
        assert message["sender"]
        assert message["text"]
        assert set(message) == {"number", "sender", "contact_info", "text"}
    assert fixture.warnings == []


def test_conversation_wrapper_is_rejected(tmp_path: Path):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["conversation"] = {
        "id": "conv_test",
        "title": "Should not exist",
        "participants": ["Alex"],
    }
    path = tmp_path / "conversation.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FixtureValidationError) as exc:
        load_fixture(path)
    assert any("$.conversation" in error for error in exc.value.errors)


def test_invalid_ok_fails_closed(tmp_path: Path):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["ok"] = False
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FixtureValidationError) as exc:
        load_fixture(path)
    assert any("$.ok" in error for error in exc.value.errors)


def test_has_more_fails_closed(tmp_path: Path):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["has_more"] = True
    payload["next_cursor"] = "cursor_2"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FixtureValidationError):
        load_fixture(path)


def test_missing_message_field_fails_schema(tmp_path: Path):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    del payload["messages"][1]["text"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FixtureValidationError) as exc:
        load_fixture(path)
    joined = "\n".join(exc.value.errors)
    assert "messages" in joined
    assert "text" in joined


def test_extra_keys_are_warned_but_preserved(tmp_path: Path):
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    payload["extra"] = {"do_not": "rewrite"}
    payload["messages"][0]["reaction"] = "tapback"
    path = tmp_path / "extra.json"
    raw = json.dumps(payload, indent=2).encode()
    path.write_bytes(raw)
    fixture = load_fixture(path)
    assert fixture.raw_bytes == raw
    assert any("extra top-level" in warning for warning in fixture.warnings)
    assert any("extra keys" in warning for warning in fixture.warnings)


def test_scenario_resolves_relative_fixture_and_reask_requires_exact_question():
    scenario = load_scenario(REASK_PATH)
    assert scenario.fixture.path == FIXTURE_PATH.resolve()
    assert scenario.final_prompt == scenario.question
    assert scenario.mode == "reask"


def test_reask_final_prompt_must_equal_question(tmp_path: Path):
    payload = json.loads(REASK_PATH.read_text(encoding="utf-8"))
    payload["final_prompt"] = "Please answer with a different question."
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FixtureValidationError) as exc:
        load_scenario(path)
    assert any("final_prompt" in error for error in exc.value.errors)


def test_tool_first_loads():
    scenario = load_scenario(TOOL_FIRST_PATH)
    assert scenario.mode == "tool_first"
    assert scenario.final_prompt == scenario.question
    assert scenario.inspection_prompt
