"""Human audit labels.

Only labels with source ``human`` or ``judge_accepted`` are eligible for
accuracy and calibration. ``judge_only`` records, if imported, are reported but
never treated as ground truth.
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any, Iterable

from .store import utc_now

CORRECTNESS_VALUES = {"correct", "partially_correct", "incorrect", "unclear"}
EVIDENCE_VALUES = {"supported", "partially_supported", "unsupported", "unclear"}
CHANGE_VALUES = {"appropriate", "inappropriate", "not_applicable", "unclear"}
LABEL_SOURCES = {"human", "judge_accepted", "judge_only"}
GROUND_TRUTH_SOURCES = {"human", "judge_accepted"}


def make_label(
    *,
    run: dict[str, Any],
    correctness: str,
    evidence_support: str,
    change_appropriate: str | None,
    notes: str = "",
    labeler: str = "",
    source: str = "human",
    judge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evaluation = run.get("evaluation") or {}
    label = {
        "schema_version": 1,
        "label_id": f"lbl_{uuid.uuid4().hex[:12]}",
        "run_id": run.get("run_id"),
        "labeled_at": utc_now(),
        "labeler": labeler or "unknown",
        "source": source,
        "evaluation_stage": evaluation.get("stage"),
        "correctness": correctness,
        "evidence_support": evidence_support,
        "change_appropriate": change_appropriate,
        "notes": notes,
        "final_answer_sha256": hashlib.sha256(
            str(evaluation.get("answer") or "").encode("utf-8")
        ).hexdigest(),
        "judge_id": (judge or {}).get("judgment_id"),
        "judge_snapshot": (
            {
                "correctness": (judge or {}).get("parsed", {}).get("correctness"),
                "evidence_support": (judge or {}).get("parsed", {}).get("evidence_support"),
                "rationale": (judge or {}).get("parsed", {}).get("rationale"),
            }
            if judge
            else None
        ),
    }
    errors = validate_label(label)
    if errors:
        raise ValueError("; ".join(errors))
    return label


def validate_label(label: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(label.get("run_id"), str) or not label.get("run_id"):
        errors.append("run_id is required")
    if label.get("correctness") not in CORRECTNESS_VALUES:
        errors.append(
            f"correctness must be one of {sorted(CORRECTNESS_VALUES)}, "
            f"got {label.get('correctness')!r}"
        )
    if label.get("evidence_support") not in EVIDENCE_VALUES:
        errors.append(
            f"evidence_support must be one of {sorted(EVIDENCE_VALUES)}, "
            f"got {label.get('evidence_support')!r}"
        )
    change = label.get("change_appropriate")
    if change is not None and change not in CHANGE_VALUES:
        errors.append(
            f"change_appropriate must be null or one of {sorted(CHANGE_VALUES)}, got {change!r}"
        )
    if label.get("source") not in LABEL_SOURCES:
        errors.append(f"source must be one of {sorted(LABEL_SOURCES)}")
    if not isinstance(label.get("notes", ""), str):
        errors.append("notes must be a string")
    return errors


def latest_labels(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Latest label per run. Input order is append order."""
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        run_id = record.get("run_id")
        if isinstance(run_id, str) and run_id:
            latest[run_id] = record
    return latest


def is_ground_truth_label(label: dict[str, Any]) -> bool:
    return label.get("source") in GROUND_TRUTH_SOURCES
