"""Atomic run, label, and judgment storage."""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import Settings
from .errors import MessageEvalError
from .fixtures import Scenario
from .transcript import render_transcript

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,180}$")


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds")


def make_run_id(scenario_id: str) -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", scenario_id).strip("-")[:50] or "run"
    return f"{stamp}_{slug}_{uuid.uuid4().hex[:8]}"


def make_judgment_id() -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"judg_{stamp}_{uuid.uuid4().hex[:8]}"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, _dt.datetime):
        return value.isoformat()
    return value


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, text)


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_jsonable(payload), ensure_ascii=False, separators=(",", ":")) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.exists():
        return records, errors
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return records, [f"{path}: {exc}"]
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{number}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{path}:{number}: expected a JSON object")
            continue
        records.append(value)
    return records, errors


def check_run_id(run_id: str) -> str:
    if not RUN_ID_RE.fullmatch(run_id):
        raise MessageEvalError(f"Invalid run id: {run_id!r}")
    return run_id


def settings_snapshot(settings: Settings) -> dict[str, Any]:
    """A safe settings snapshot. API keys are never included."""
    payload = asdict(settings)
    payload.pop("groq_api_key", None)
    payload.pop("phoenix_api_key", None)
    payload = _jsonable(payload)
    payload["api_key_configured"] = bool(settings.groq_api_key)
    payload["phoenix_configured"] = bool(
        settings.phoenix_collector_endpoint and settings.phoenix_api_key
    )
    return payload


class RunStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.runs_dir = Path(settings.runs_dir)
        self.labels_dir = Path(settings.labels_dir)
        self.judgments_dir = Path(settings.judgments_dir)
        self.analysis_dir = Path(settings.analysis_dir)
        self.index_path = self.runs_dir / "runs.jsonl"
        self.labels_path = self.labels_dir / "labels.jsonl"
        self.judgments_path = self.judgments_dir / "judgments.jsonl"

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / check_run_id(run_id)

    def create_run(self, scenario: Scenario, run_id: str | None = None) -> tuple[str, Path]:
        run_id = run_id or make_run_id(scenario.id)
        check_run_id(run_id)
        directory = self.run_dir(run_id)
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise MessageEvalError(
                f"Run ID {run_id!r} already exists at {directory}. "
                f"Choose a new --run-id, or inspect it with "
                f"`message-eval show --run-id {run_id}`."
            ) from exc
        # Exact bytes, not a reserialized object.
        atomic_write_bytes(directory / "fixture.json", scenario.fixture.raw_bytes)
        atomic_write_bytes(directory / "scenario.json", scenario.raw_bytes)
        atomic_write_json(
            directory / "fixture.meta.json",
            {
                **scenario.fixture.summary(),
                "original_source_path": str(scenario.fixture.path),
                "run_id": run_id,
                "saved_at": utc_now(),
                "note": "fixture.json is the exact tool-result text; this metadata file is separate",
            },
        )
        return run_id, directory

    def write_run(self, run_id: str, record: dict[str, Any]) -> Path:
        path = self.run_dir(run_id) / "run.json"
        atomic_write_json(path, record)
        return path

    def finalize_run(self, run_id: str, record: dict[str, Any], *, index: bool = True) -> Path:
        path = self.write_run(run_id, record)
        atomic_write_text(self.run_dir(run_id) / "transcript.md", render_transcript(record))
        if index:
            append_jsonl(self.index_path, self.index_record(record))
        return path

    def index_record(self, record: dict[str, Any]) -> dict[str, Any]:
        final = record.get("evaluation") or {}
        confidence = final.get("confidence") or {}
        return {
            "run_id": record.get("run_id"),
            "created_at": record.get("created_at"),
            "completed_at": record.get("completed_at"),
            "scenario_id": (record.get("scenario") or {}).get("id"),
            "mode": (record.get("scenario") or {}).get("mode"),
            "condition": (record.get("scenario") or {}).get("condition"),
            "status": record.get("status"),
            "model": record.get("model"),
            "tool_called": record.get("outcomes", {}).get("tool_use", {}).get("called"),
            "tool_call_count": record.get("outcomes", {}).get("tool_use", {}).get("call_count"),
            "final_answer_chars": len(final.get("answer") or ""),
            "final_confidence": confidence.get("probability"),
            "error_count": len(record.get("errors") or []),
            "path": f"runs/{record.get('run_id')}/run.json",
        }

    def load_run(self, run_id: str) -> dict[str, Any]:
        path = self.run_dir(run_id) / "run.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise MessageEvalError(f"Run not found: {run_id}") from exc
        except json.JSONDecodeError as exc:
            raise MessageEvalError(f"Run record is corrupt: {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise MessageEvalError(f"Run record is not an object: {path}")
        return data

    def load_saved_fixture(self, run_id: str) -> str:
        path = self.run_dir(run_id) / "fixture.json"
        try:
            return path.read_bytes().decode("utf-8")
        except FileNotFoundError as exc:
            raise MessageEvalError(f"Saved fixture not found for run {run_id}") from exc
        except UnicodeDecodeError as exc:
            raise MessageEvalError(f"Saved fixture for run {run_id} is not UTF-8") from exc

    def load_saved_scenario(self, run_id: str) -> dict[str, Any]:
        path = self.run_dir(run_id) / "scenario.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise MessageEvalError(f"Saved scenario not found for run {run_id}") from exc
        if not isinstance(value, dict):
            raise MessageEvalError(f"Saved scenario for run {run_id} is not an object")
        return value

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return runs
        for child in sorted(self.runs_dir.iterdir()):
            if not child.is_dir():
                continue
            path = child / "run.json"
            if not path.exists():
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(value, dict):
                runs.append(value)
        runs.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        return runs

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------
    def append_label(self, label: dict[str, Any]) -> Path:
        append_jsonl(self.labels_path, label)
        return self.labels_path

    def load_labels(self, path: Path | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        return read_jsonl(path or self.labels_path)

    # ------------------------------------------------------------------
    # Judgments
    # ------------------------------------------------------------------
    def save_judgment(self, judgment: dict[str, Any]) -> Path:
        judgment_id = str(judgment.get("judgment_id") or make_judgment_id())
        path = self.judgments_dir / "raw" / f"{judgment_id}.json"
        atomic_write_json(path, judgment)
        append_jsonl(self.judgments_path, judgment)
        return path

    def load_judgments(self, run_id: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        records, errors = read_jsonl(self.judgments_path)
        if run_id is not None:
            records = [r for r in records if r.get("run_id") == run_id]
        return records, errors

    def latest_judgment(self, run_id: str) -> dict[str, Any] | None:
        records, _ = self.load_judgments(run_id)
        if not records:
            return None
        return records[-1]

    # ------------------------------------------------------------------
    # Analysis artifacts
    # ------------------------------------------------------------------
    def write_analysis(self, name: str, payload: dict[str, Any]) -> Path:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.analysis_dir / f"{name}_{stamp}.json"
        atomic_write_json(path, payload)
        return path


def iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    records, _ = read_jsonl(path)
    yield from records


def safe_headers(headers: Any) -> dict[str, str]:
    """Keep response headers but never keep credential-like values."""
    if not headers:
        return {}
    try:
        items: Iterable[tuple[Any, Any]] = headers.items()
    except AttributeError:
        return {}
    blocked = {"authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key"}
    return {
        str(key): str(value)
        for key, value in items
        if str(key).lower() not in blocked
    }
