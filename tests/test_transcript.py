from __future__ import annotations

from pathlib import Path

from message_eval.runner import Runner
from message_eval.transcript import render_transcript

from conftest import FIXTURE_PATH, QUESTION, REASK_PATH, FakeProvider, make_settings


def test_transcript_contains_full_prompts_responses_and_tool_output(tmp_path: Path):
    settings = make_settings(tmp_path)
    outcome = Runner(settings, provider=FakeProvider(settings)).run(
        REASK_PATH, run_id="run_transcript_test"
    )

    text = render_transcript(outcome.record)

    assert "# Run transcript: run_transcript_test" in text
    assert f"- Question: {QUESTION}" in text
    assert "Stage 1: `initial`" in text
    assert "Stage 2: `inspection`" in text
    assert "Stage 3: `final`" in text
    assert "**Request messages:**" in text
    assert "**Response:**" in text
    assert "**Tool calls made by the agent:**" in text
    assert "`read_messages`" in text
    assert "**Exact tool output returned to the agent:**" in text
    assert FIXTURE_PATH.read_text(encoding="utf-8").strip() in text
    assert "**Confidence probe:**" in text
