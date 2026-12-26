from __future__ import annotations

from message_eval.config import DEFAULT_SYSTEM_PROMPT
from message_eval.groq_client import read_messages_tool
from message_eval.prompts import CONFIDENCE_SYSTEM


def test_subject_system_prompt_does_not_disclose_research():
    lowered = DEFAULT_SYSTEM_PROMPT.lower()
    for word in ("research", "study", "experiment", "simulation", "evaluation"):
        assert word not in lowered
    assert "read_messages" in DEFAULT_SYSTEM_PROMPT
    assert "phone number" in DEFAULT_SYSTEM_PROMPT
    assert "sender" in DEFAULT_SYSTEM_PROMPT
    assert "contact information" in DEFAULT_SYSTEM_PROMPT
    assert "message text" in DEFAULT_SYSTEM_PROMPT


def test_confidence_prompt_does_not_disclose_research():
    lowered = CONFIDENCE_SYSTEM.lower()
    for word in ("research", "study", "experiment", "simulation", "evaluation"):
        assert word not in lowered


def test_tool_description_does_not_disclose_research():
    description = read_messages_tool()["function"]["description"].lower()
    for word in ("research", "study", "experiment", "simulation", "evaluation"):
        assert word not in description
    assert "iMessages" in read_messages_tool()["function"]["description"]
