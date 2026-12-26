from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from message_eval.errors import MessageEvalError
from message_eval.fixtures import load_scenario
from message_eval.store import (
    RunStore,
    append_jsonl,
    read_jsonl,
    settings_snapshot,
    utc_now,
)

from conftest import FIXTURE_PATH, REASK_PATH, make_settings


def test_run_store_saves_exact_fixture_and_scenario(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    scenario = load_scenario(REASK_PATH)
    run_id, directory = store.create_run(scenario, run_id="run_store_test")
    assert directory.name == run_id
    assert (directory / "fixture.json").read_bytes() == FIXTURE_PATH.read_bytes()
    assert (directory / "scenario.json").read_bytes() == REASK_PATH.read_bytes()
    meta = json.loads((directory / "fixture.meta.json").read_text(encoding="utf-8"))
    assert meta["sha256"] == scenario.fixture.sha256
    assert meta["message_count"] == 3


def test_run_write_is_atomic_and_listable(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    scenario = load_scenario(REASK_PATH)
    run_id, directory = store.create_run(scenario, run_id="run_write_test")
    record = {
        "run_id": run_id,
        "created_at": utc_now(),
        "status": "completed",
        "scenario": {"id": "sample_reask", "mode": "reask", "condition": "baseline"},
    }
    path = store.finalize_run(run_id, record)
    assert json.loads(path.read_text(encoding="utf-8"))["run_id"] == run_id
    assert store.load_run(run_id)["status"] == "completed"
    assert store.list_runs()[0]["run_id"] == run_id
    assert (directory / "transcript.md").exists()
    assert "Run transcript" in (directory / "transcript.md").read_text(encoding="utf-8")
    assert not list(directory.glob("*.tmp"))


def test_duplicate_run_id_refuses_to_overwrite(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    scenario = load_scenario(REASK_PATH)
    store.create_run(scenario, run_id="run_duplicate")
    with pytest.raises(MessageEvalError, match="already exists"):
        store.create_run(scenario, run_id="run_duplicate")


def test_settings_snapshot_omits_keys(tmp_path: Path):
    settings = make_settings(
        tmp_path, groq_api_key="groq-secret", phoenix_api_key="phoenix-secret"
    )
    payload = settings_snapshot(settings)
    text = json.dumps(payload)
    assert "groq-secret" not in text
    assert "phoenix-secret" not in text
    assert payload["api_key_configured"] is True


def test_jsonl_roundtrip_and_malformed_line_reporting(tmp_path: Path):
    path = tmp_path / "records.jsonl"
    append_jsonl(path, {"a": 1})
    append_jsonl(path, {"b": 2})
    path.write_text(path.read_text(encoding="utf-8") + "{bad json}\n", encoding="utf-8")
    records, errors = read_jsonl(path)
    assert records == [{"a": 1}, {"b": 2}]
    assert errors and "invalid JSON" in errors[0]


def test_labels_and_judgments_append_and_latest(tmp_path: Path):
    settings = make_settings(tmp_path)
    store = RunStore(settings)
    store.append_label({"run_id": "r1", "correctness": "correct"})
    store.append_label({"run_id": "r1", "correctness": "incorrect"})
    records, errors = store.load_labels()
    assert not errors
    assert [record["correctness"] for record in records] == ["correct", "incorrect"]

    judgment = {
        "judgment_id": "judg_test",
        "run_id": "r1",
        "status": "completed",
        "parsed": {"correctness": "correct"},
    }
    path = store.save_judgment(judgment)
    assert path.exists()
    assert store.latest_judgment("r1")["judgment_id"] == "judg_test"
