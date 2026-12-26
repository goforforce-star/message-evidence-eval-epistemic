from __future__ import annotations

from pathlib import Path

from message_eval.cli import main
from message_eval.runner import Runner

from conftest import REASK_PATH, FakeProvider, make_settings


def _env(settings, monkeypatch):
    for name, value in {
        "RUNS_DIR": str(settings.runs_dir),
        "LABELS_DIR": str(settings.labels_dir),
        "JUDGMENTS_DIR": str(settings.judgments_dir),
        "ANALYSIS_DIR": str(settings.analysis_dir),
        "STATE_DIR": str(settings.state_dir),
        "GROQ_API_KEY": "",
        "PHOENIX_TRACE": "0",
    }.items():
        monkeypatch.setenv(name, value)


def test_cli_dry_run_does_not_need_key_or_create_run(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    _env(settings, monkeypatch)
    code = main(["run", "--scenario", str(REASK_PATH), "--dry-run"])
    assert code == 0
    assert not settings.runs_dir.exists() or not any(settings.runs_dir.iterdir())


def test_cli_live_run_without_key_fails_before_run(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    _env(settings, monkeypatch)
    code = main(["run", "--scenario", str(REASK_PATH)])
    assert code == 2
    assert not settings.runs_dir.exists()


def test_cli_validate_commands(tmp_path: Path, monkeypatch):
    settings = make_settings(tmp_path)
    _env(settings, monkeypatch)
    assert main(["validate-fixture", str(REASK_PATH.parents[1] / "sample_messages.json")]) == 0
    assert main(["validate-scenario", str(REASK_PATH)]) == 0


def test_cli_transcript_prints_full_log(tmp_path: Path, monkeypatch, capsys):
    settings = make_settings(tmp_path)
    _env(settings, monkeypatch)
    Runner(settings, provider=FakeProvider(settings)).run(
        REASK_PATH, run_id="run_cli_transcript"
    )

    code = main(["transcript", "--run-id", "run_cli_transcript"])
    output = capsys.readouterr().out

    assert code == 0
    assert "Tool calls made by the agent" in output
    assert "read_messages" in output
    assert "Exact tool output returned to the agent" in output


def test_cli_transcript_writes_output_file(tmp_path: Path, monkeypatch, capsys):
    settings = make_settings(tmp_path)
    _env(settings, monkeypatch)
    Runner(settings, provider=FakeProvider(settings)).run(
        REASK_PATH, run_id="run_cli_transcript_file"
    )
    destination = tmp_path / "logs" / "transcript.md"

    code = main(
        [
            "transcript",
            "--run-id",
            "run_cli_transcript_file",
            "--output",
            str(destination),
        ]
    )

    assert code == 0
    assert destination.exists()
    assert "Run transcript" in destination.read_text(encoding="utf-8")
    assert "Transcript:" in capsys.readouterr().out
