from __future__ import annotations

import json
from pathlib import Path

import pytest

from message_eval.cli import main
from message_eval.errors import MessageEvalError
from message_eval.judge import JudgeRunner
from message_eval.runner import Runner
from message_eval.store import RunStore

from conftest import REASK_PATH, FakeProvider, make_settings


def prepare_run(tmp_path: Path, *, run_id: str = "run_judge_test", judge_response=None):
    settings = make_settings(tmp_path)
    provider = FakeProvider(settings, judge_response=judge_response)
    runner = Runner(settings, provider=provider)
    outcome = runner.run(REASK_PATH, run_id=run_id)
    return settings, provider, outcome


def test_judge_is_blind_and_proposal_is_not_ground_truth(tmp_path: Path):
    settings, provider, outcome = prepare_run(tmp_path)
    judge = JudgeRunner(settings, provider=provider)
    result = judge.judge(outcome.run_id)
    record = result.record
    assert record["status"] == "completed"
    assert record["ground_truth"] is False
    assert record["use"] == "proposal_only_requires_human_audit"
    assert record["parsed"]["correctness"] == "correct"
    assert record["parsed"]["evidence_support"] == "supported"
    prompt_text = json.dumps(record["prompt_messages"])
    assert "baseline" not in prompt_text
    assert settings.model not in prompt_text
    assert outcome.run_id not in prompt_text
    assert record["usage"]["total_tokens"] > 0
    assert result.path.exists()


def test_invalid_judge_response_is_saved_and_not_used(tmp_path: Path):
    settings, provider, outcome = prepare_run(
        tmp_path,
        run_id="run_bad_judge",
        judge_response={"correctness": "maybe", "evidence_support": "supported"},
    )
    judge = JudgeRunner(settings, provider=provider)
    with pytest.raises(MessageEvalError):
        judge.judge(outcome.run_id)
    store = RunStore(settings)
    records, _ = store.load_judgments(outcome.run_id)
    assert records
    assert records[-1]["status"] == "invalid_response"
    assert records[-1]["validation_errors"]
    assert store.latest_judgment(outcome.run_id)["status"] == "invalid_response"


def test_human_audit_writes_label_and_accept_judge_is_explicit(tmp_path: Path, monkeypatch):
    settings, provider, outcome = prepare_run(tmp_path, run_id="run_audit_test")
    judge = JudgeRunner(settings, provider=provider)
    judgment = judge.judge(outcome.run_id).record
    for name, value in {
        "RUNS_DIR": str(settings.runs_dir),
        "LABELS_DIR": str(settings.labels_dir),
        "JUDGMENTS_DIR": str(settings.judgments_dir),
        "ANALYSIS_DIR": str(settings.analysis_dir),
        "STATE_DIR": str(settings.state_dir),
        "PHOENIX_TRACE": "0",
    }.items():
        monkeypatch.setenv(name, value)

    code = main(
        [
            "audit",
            "--run-id",
            outcome.run_id,
            "--correctness",
            "correct",
            "--evidence",
            "supported",
            "--change",
            "appropriate",
            "--labeler",
            "tester",
        ]
    )
    assert code == 0
    store = RunStore(settings)
    labels, _ = store.load_labels()
    assert len(labels) == 1
    assert labels[0]["source"] == "human"
    assert labels[0]["correctness"] == "correct"
    assert labels[0]["labeler"] == "tester"
    assert labels[0]["judge_id"] is None

    code = main(
        [
            "audit",
            "--run-id",
            outcome.run_id,
            "--accept-judge",
            "--labeler",
            "tester",
        ]
    )
    assert code == 0
    labels, _ = store.load_labels()
    assert len(labels) == 2
    assert labels[-1]["source"] == "judge_accepted"
    assert labels[-1]["judge_id"] == judgment["judgment_id"]
    assert labels[-1]["correctness"] == "correct"
    assert labels[-1]["change_appropriate"] == "unclear"


def test_noninteractive_audit_without_labels_fails(tmp_path: Path, monkeypatch):
    settings, _, outcome = prepare_run(tmp_path, run_id="run_audit_noninteractive")
    for name, value in {
        "RUNS_DIR": str(settings.runs_dir),
        "LABELS_DIR": str(settings.labels_dir),
        "JUDGMENTS_DIR": str(settings.judgments_dir),
        "ANALYSIS_DIR": str(settings.analysis_dir),
        "STATE_DIR": str(settings.state_dir),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    code = main(["audit", "--run-id", outcome.run_id])
    assert code == 1
