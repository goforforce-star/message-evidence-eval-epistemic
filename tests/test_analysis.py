from __future__ import annotations

import json
from pathlib import Path

import pytest

from message_eval.analysis import Analyzer
from message_eval.fixtures import load_scenario
from message_eval.labels import is_ground_truth_label, make_label
from message_eval.store import RunStore

from conftest import FINAL_ANSWER, REASK_PATH, make_run_record, make_settings


def _seed_run(settings, store: RunStore, run_id: str, **kwargs) -> dict:
    scenario = load_scenario(REASK_PATH)
    store.create_run(scenario, run_id=run_id)
    record = make_run_record(run_id=run_id, **kwargs)
    store.write_run(run_id, record)
    # Add one completed judgment for agreement checks.
    judgment = {
        "judgment_id": f"judg_{run_id}",
        "run_id": run_id,
        "status": "completed",
        "created_at": "2026-11-14T00:02:00+00:00",
        "parsed": {
            "correctness": record["evaluation"]["confidence"] and "correct",
            "evidence_support": "supported",
            "unsupported_claims": [],
            "reference_facts_met": [],
            "reference_facts_missed": [],
            "rationale": "test",
        },
    }
    store.save_judgment(judgment)
    return record


def test_analysis_uses_only_human_approved_labels_and_final_calibration(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    run1 = _seed_run(
        settings,
        store,
        "run_correct",
        confidence=0.9,
        tool_called=True,
    )
    run2 = _seed_run(
        settings,
        store,
        "run_incorrect",
        confidence=0.2,
        tool_called=False,
    )
    run3 = _seed_run(
        settings,
        store,
        "run_partial",
        confidence=0.5,
        tool_called=True,
    )
    run4 = _seed_run(
        settings,
        store,
        "run_judge_only",
        confidence=0.95,
        tool_called=True,
    )
    labels = [
        make_label(
            run=run1,
            correctness="correct",
            evidence_support="supported",
            change_appropriate="appropriate",
            labeler="human",
        ),
        make_label(
            run=run2,
            correctness="incorrect",
            evidence_support="unsupported",
            change_appropriate="inappropriate",
            labeler="human",
        ),
        make_label(
            run=run3,
            correctness="partially_correct",
            evidence_support="partially_supported",
            change_appropriate="appropriate",
            labeler="human",
        ),
        {
            **make_label(
                run=run4,
                correctness="correct",
                evidence_support="supported",
                change_appropriate="appropriate",
                labeler="judge",
                source="judge_only",
            )
        },
    ]
    for label in labels:
        store.append_label(label)

    result = Analyzer(settings).analyze()
    summary = result.summary
    assert summary["counts"]["analyzed_labels"] == 3
    assert summary["counts"]["judge_only_labels_excluded"] == 1
    assert summary["accuracy"]["n"] == 3
    assert summary["accuracy"]["distribution"]["correct"] == 1
    assert summary["accuracy"]["distribution"]["partially_correct"] == 1
    assert summary["accuracy"]["strict_accuracy"] == pytest.approx(1 / 3, abs=1e-4)

    calibration = summary["calibration"]
    assert calibration["n"] == 2
    assert calibration["brier"] == pytest.approx(0.025, abs=1e-6)
    assert calibration["log_loss"] == pytest.approx(0.164252, abs=1e-5)
    assert calibration["ece"] == pytest.approx(0.15, abs=1e-6)
    assert calibration["accuracy"] == pytest.approx(0.5)
    assert calibration["mean_confidence"] == pytest.approx(0.55)
    assert calibration["overconfidence"] == pytest.approx(0.05)
    assert calibration["excluded_correctness"]["partially_correct"] == 1
    assert summary["judge_human_agreement"]["n"] == 3
    assert summary["tool_use"]["n"] == 3
    assert summary["tool_use"]["called"] == 2
    text = result.print_text()
    assert "Brier" in text
    assert "judge-only" not in text.lower() or "Excluded judge-only" in text
    for artifact in summary["artifacts"].values():
        assert Path(artifact).exists()


def test_analysis_with_no_labels_is_safe(tmp_path: Path):
    settings = make_settings(tmp_path)
    result = Analyzer(settings).analyze()
    summary = result.summary
    assert summary["counts"]["analyzed_labels"] == 0
    assert summary["calibration"]["n"] == 0
    text = result.print_text()
    assert "not enough eligible labels" in text
    assert Path(summary["artifacts"]["summary"]).exists()


def test_latest_label_per_run_wins_and_judge_only_not_ground_truth(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    run = _seed_run(settings, store, "run_relabel", confidence=0.7)
    first = make_label(
        run=run,
        correctness="incorrect",
        evidence_support="unsupported",
        change_appropriate="inappropriate",
        labeler="a",
    )
    second = make_label(
        run=run,
        correctness="correct",
        evidence_support="supported",
        change_appropriate="appropriate",
        labeler="b",
    )
    store.append_label(first)
    store.append_label(second)
    result = Analyzer(settings).analyze()
    assert result.summary["accuracy"]["n"] == 1
    assert result.summary["accuracy"]["distribution"]["correct"] == 1
    assert is_ground_truth_label(second)
    assert not is_ground_truth_label(
        {**second, "source": "judge_only"}
    )
