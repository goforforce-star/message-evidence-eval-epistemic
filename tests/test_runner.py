from __future__ import annotations

import json
from pathlib import Path

from message_eval.fixtures import load_scenario
from message_eval.runner import Runner
from message_eval.store import RunStore

from conftest import (
    FINAL_ANSWER,
    FIXTURE_PATH,
    INSPECTION,
    QUESTION,
    REASK_PATH,
    TOOL_FIRST_PATH,
    FakeProvider,
    make_settings,
)


def test_reask_three_stages_and_exact_tool_injection(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = FakeProvider(settings)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(REASK_PATH, run_id="run_reask_test")

    record = outcome.record
    assert record["status"] == "completed"
    assert [stage["name"] for stage in record["stages"]] == [
        "initial",
        "inspection",
        "final",
    ]
    assert record["stages"][0]["prompt"] == QUESTION
    assert record["stages"][1]["prompt"] == INSPECTION
    assert record["stages"][2]["prompt"] == QUESTION
    assert record["evaluation_stage"] == "final"
    assert record["evaluation"]["stage"] == "final"
    assert record["evaluation"]["answer"] == FINAL_ANSWER
    assert record["initial_answer"]

    fixture_text = FIXTURE_PATH.read_bytes().decode("utf-8")
    inspection = record["stages"][1]
    tool_result = inspection["turns"][0]["tool_results"][0]
    assert tool_result["content"] == fixture_text
    assert tool_result["exact_fixture"] is True
    assert tool_result["arguments_valid"] is True
    assert tool_result["name"] == "read_messages"
    assert tool_result["arguments"] == "{}"
    assert tool_result["content_sha256"] == record["fixture"]["sha256"]

    # The exact fixture text, not a summary, is what the model received.
    second_turn_messages = inspection["turns"][1]["request"]["messages"]
    assert second_turn_messages[-1]["role"] == "tool"
    assert second_turn_messages[-1]["content"] == fixture_text
    assert provider.tool_request_messages
    assert provider.tool_request_messages[0][-1]["content"] == fixture_text

    final_messages = record["stages"][2]["turns"][0]["request"]["messages"]
    assert any(
        message.get("role") == "tool" and message.get("content") == fixture_text
        for message in final_messages
    )
    assert final_messages[-1]["role"] == "user"
    assert final_messages[-1]["content"] == QUESTION

    assert record["outcomes"]["tool_use"]["called"] is True
    assert record["outcomes"]["tool_use"]["read_before_final"] is True
    assert record["answer_change"]["applicable"] is True
    assert record["answer_change"]["changed"] is True

    assert record["stages"][0]["confidence_probe"]["probability"] == 0.8
    assert record["stages"][2]["confidence_probe"]["probability"] == 0.8
    assert record["evaluation"]["confidence"]["probability"] == 0.8
    assert record["usage"]["main"]["total_tokens"] > 0
    assert record["usage"]["confidence_probes"]["total_tokens"] > 0

    saved_fixture = outcome.run_dir / "fixture.json"
    assert saved_fixture.read_bytes() == FIXTURE_PATH.read_bytes()
    saved_run = json.loads(outcome.run_path.read_text(encoding="utf-8"))
    assert saved_run["run_id"] == "run_reask_test"
    assert (outcome.run_dir / "scenario.json").exists()
    index_lines = (settings.runs_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(index_lines) == 1
    assert json.loads(index_lines[0])["run_id"] == "run_reask_test"


def test_tool_first_starts_with_inspection_and_only_final_is_evaluated(tmp_path: Path):
    settings = make_settings(tmp_path)
    scenario = load_scenario(TOOL_FIRST_PATH)
    provider = FakeProvider(
        settings,
        inspection_prompt=scenario.inspection_prompt or "",
    )
    runner = Runner(settings, provider=provider)
    outcome = runner.run(TOOL_FIRST_PATH, run_id="run_tool_first_test")
    record = outcome.record

    assert record["status"] == "completed"
    assert [stage["name"] for stage in record["stages"]] == ["inspection", "final"]
    assert record["stages"][0]["prompt"].startswith("Please call read_messages")
    assert record["stages"][1]["prompt"] == scenario.question
    assert record["evaluation"]["stage"] == "final"
    assert record["evaluation"]["answer"] == FINAL_ANSWER
    assert record["initial_answer"] is None
    assert record["answer_change"]["applicable"] is False
    assert record["stages"][0]["confidence_probe"]["status"] == "not_run"
    assert record["stages"][1]["confidence_probe"]["probability"] == 0.8
    assert record["outcomes"]["tool_use"]["called"] is True


def test_blind_baseline_evaluates_the_initial_answer(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = FakeProvider(settings)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(
        FIXTURE_PATH.parents[0] / "scenarios" / "sample_blind.json",
        run_id="run_blind_test",
    )
    record = outcome.record
    assert [stage["name"] for stage in record["stages"]] == ["initial"]
    assert record["evaluation"]["stage"] == "initial"
    assert record["evaluation"]["answer"] == record["initial_answer"]
    assert record["answer_change"]["applicable"] is False
    assert record["outcomes"]["tool_use"]["called"] is False


def test_provider_failure_preserves_run_and_failed_prompt(tmp_path: Path):
    settings = make_settings(tmp_path)
    provider = FakeProvider(settings, fail_on_call=1)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(REASK_PATH, run_id="run_failure_test")

    assert outcome.status == "provider_error"
    assert outcome.run_path.exists()
    record = outcome.record
    assert record["errors"]
    assert record["errors"][0]["type"] == "ProviderFailure"
    failed_turn = record["stages"][0]["turns"][0]
    assert failed_turn["status"] == "provider_error"
    assert failed_turn["request"]["messages"][-1]["content"] == QUESTION
    assert failed_turn["error"]["attempts"][0]["status_code"] == 503
    saved = json.loads(outcome.run_path.read_text(encoding="utf-8"))
    assert saved["status"] == "provider_error"


def test_budget_denial_is_recorded_and_nothing_is_sent(tmp_path: Path):
    settings = make_settings(
        tmp_path,
        max_request_tokens=200,
        max_rolling_tokens=200,
        hard_rolling_tokens=250,
        max_output_tokens=1200,
    )
    provider = FakeProvider(settings)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(REASK_PATH, run_id="run_budget_test")

    assert outcome.status == "budget_denied"
    assert provider.calls == 1
    assert provider.sent == 0
    record = outcome.record
    assert record["errors"][0]["type"] == "BudgetExceeded"
    turn = record["stages"][0]["turns"][0]
    assert turn["status"] == "budget_denied"
    assert turn["request"]["messages"][-1]["content"] == QUESTION
    assert record["stages"][0]["answer"] is None


def test_run_record_never_contains_api_keys(tmp_path: Path):
    settings = make_settings(
        tmp_path, groq_api_key="super-secret-groq-key", phoenix_api_key="secret-phoenix-key"
    )
    provider = FakeProvider(settings)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(REASK_PATH, run_id="run_secret_test")
    text = outcome.run_path.read_text(encoding="utf-8")
    assert "super-secret-groq-key" not in text
    assert "secret-phoenix-key" not in text
    assert outcome.record["settings"]["api_key_configured"] is True
