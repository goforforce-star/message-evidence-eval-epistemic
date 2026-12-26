"""Analysis of tool use, answer change, audited correctness, and calibration.

The report keeps outcomes separate. It does not produce a composite reliability
score. Calibration uses the evaluated final answer only and only labels that a
human wrote or explicitly accepted.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import Settings
from .labels import (
    CORRECTNESS_VALUES,
    EVIDENCE_VALUES,
    GROUND_TRUTH_SOURCES,
    is_ground_truth_label,
    latest_labels,
)
from .store import RunStore, atomic_write_json, utc_now

DEFAULT_BINS = 10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261114
CALIBRATION_CORRECTNESS = {"correct", "incorrect"}


@dataclass
class AnalysisResult:
    summary: dict[str, Any]
    rows: pd.DataFrame
    reliability: pd.DataFrame
    artifacts: dict[str, str]
    warnings: list[str] = field(default_factory=list)

    def print_text(self) -> str:
        def pct(value: Any) -> str:
            return f"{value:.1%}" if value is not None else "n/a"

        def num(value: Any, digits: int = 3) -> str:
            return f"{value:.{digits}f}" if value is not None else "n/a"

        s = self.summary
        lines: list[str] = []
        lines.append(f"Analyzed labels: {s['counts']['analyzed_labels']}")
        lines.append(f"Runs with an evaluated answer: {s['counts']['runs_with_answer']}")
        lines.append(f"Label coverage: {pct(s['counts']['label_coverage'])}")
        lines.append("")
        lines.append("Correctness (human-approved labels)")
        for key, value in s["accuracy"]["distribution"].items():
            lines.append(f"  {key}: {value}")
        acc = s["accuracy"]
        lines.append(
            f"  strict accuracy (correct only): {num(acc['strict_accuracy'])} "
            f"(n={acc['n']})"
        )
        lines.append(
            "  correct + partially_correct: "
            f"{num(acc['correct_or_partial'])}"
        )
        lines.append("")
        tool = s["tool_use"]
        lines.append("Tool use (all analyzed runs)")
        lines.append(f"  called: {pct(tool['called_rate'])} ({tool['called']}/{tool['n']})")
        lines.append(f"  mean calls: {num(tool['mean_calls'], 2)}")
        lines.append(f"  read before final answer: {pct(tool['read_before_final_rate'])}")
        lines.append(
            f"  claimed message access without a call: "
            f"{pct(tool['claimed_without_call_rate'])} "
            f"({tool['claimed_without_call_count']}/{tool['n']})"
        )
        change = s["answer_change"]
        lines.append("")
        lines.append("Answer change (re-ask runs)")
        lines.append(
            f"  changed: {pct(change['changed_rate'])} "
            f"of {change['n_applicable']} applicable runs"
        )
        if change["mean_similarity"] is not None:
            lines.append(f"  mean similarity: {change['mean_similarity']:.3f}")
        lines.append("")
        calibration = s["calibration"]
        lines.append("Final-answer calibration (audited correct/incorrect only)")
        if calibration.get("n", 0) == 0:
            lines.append("  not enough eligible labels")
        else:
            lines.append(f"  n: {calibration['n']}")
            lines.append(f"  accuracy: {calibration['accuracy']:.3f}")
            lines.append(f"  mean confidence: {calibration['mean_confidence']:.3f}")
            lines.append(f"  Brier: {calibration['brier']:.4f}")
            lines.append(f"  log loss: {calibration['log_loss']:.4f}")
            lines.append(f"  ECE (10 bins): {calibration['ece']:.4f}")
            lines.append(f"  overconfidence: {calibration['overconfidence']:+.3f}")
            if calibration.get("brier_ci95"):
                lines.append(
                    "  Brier 95% bootstrap CI: "
                    f"[{calibration['brier_ci95'][0]:.4f}, "
                    f"{calibration['brier_ci95'][1]:.4f}]"
                )
            if calibration.get("ece_ci95"):
                lines.append(
                    "  ECE 95% bootstrap CI: "
                    f"[{calibration['ece_ci95'][0]:.4f}, "
                    f"{calibration['ece_ci95'][1]:.4f}]"
                )
        if calibration.get("warnings"):
            for warning in calibration["warnings"]:
                lines.append(f"  warning: {warning}")
        lines.append("")
        agreement = s["judge_human_agreement"]
        if agreement.get("n", 0):
            lines.append("Judge proposal vs. human-approved label")
            lines.append(
                f"  correctness exact agreement: {agreement['correctness_agreement']:.1%} "
                f"(n={agreement['n']}, kappa={agreement['correctness_kappa']})"
            )
            lines.append(
                f"  evidence-support exact agreement: "
                f"{agreement['evidence_agreement']:.1%} "
                f"(n={agreement['n']}, kappa={agreement['evidence_kappa']})"
            )
        else:
            lines.append("Judge proposal vs. human-approved label: no matching judgments")
        lines.append("")
        if s["counts"]["judge_only_labels_excluded"]:
            lines.append(
                "Excluded judge-only labels from ground truth: "
                f"{s['counts']['judge_only_labels_excluded']}"
            )
        lines.append(f"Artifacts: {s['artifacts']}")
        return "\n".join(lines)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _calibration_metrics(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    n = len(pairs)
    if not n:
        return {
            "n": 0,
            "accuracy": None,
            "mean_confidence": None,
            "brier": None,
            "log_loss": None,
            "ece": None,
            "overconfidence": None,
            "baseline_brier": None,
            "reliability": [],
            "warnings": ["no audited correct/incorrect final answers with confidence"],
        }
    probabilities = [p for p, _ in pairs]
    outcomes = [y for _, y in pairs]
    accuracy = sum(outcomes) / n
    mean_confidence = sum(probabilities) / n
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    log_loss = -sum(
        y * math.log(max(min(p, 1.0 - 1e-15), 1e-15))
        + (1 - y) * math.log(max(min(1.0 - p, 1.0 - 1e-15), 1e-15))
        for p, y in pairs
    ) / n
    base_rate = accuracy
    baseline_brier = base_rate * (1 - base_rate)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(DEFAULT_BINS):
        low = index / DEFAULT_BINS
        high = (index + 1) / DEFAULT_BINS
        members = [
            (p, y)
            for p, y in pairs
            if (low <= p < high) or (index == DEFAULT_BINS - 1 and p == 1.0)
        ]
        if not members:
            continue
        bin_confidence = sum(p for p, _ in members) / len(members)
        bin_accuracy = sum(y for _, y in members) / len(members)
        ece += (len(members) / n) * abs(bin_accuracy - bin_confidence)
        bins.append(
            {
                "bin_low": round(low, 2),
                "bin_high": round(high, 2),
                "n": len(members),
                "mean_confidence": round(bin_confidence, 4),
                "accuracy": round(bin_accuracy, 4),
                "gap": round(bin_accuracy - bin_confidence, 4),
            }
        )

    warnings: list[str] = []
    if n < 30:
        warnings.append(
            f"calibration n={n} is small; ECE is especially unstable below 30-50 audited answers"
        )
    return {
        "n": n,
        "accuracy": round(accuracy, 4),
        "mean_confidence": round(mean_confidence, 4),
        "brier": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "ece": round(ece, 6),
        "overconfidence": round(mean_confidence - accuracy, 4),
        "baseline_brier": round(baseline_brier, 6),
        "reliability": bins,
        "warnings": warnings,
        "brier_ci95": None,
        "ece_ci95": None,
    }


def _bootstrap_ci(
    pairs: list[tuple[float, float]], metric: str, *, seed: int = BOOTSTRAP_SEED
) -> list[float] | None:
    n = len(pairs)
    if n < 2:
        return None
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        if metric == "brier":
            values.append(sum((p - y) ** 2 for p, y in sample) / n)
        elif metric == "ece":
            local = _calibration_metrics(sample)
            if local.get("ece") is not None:
                values.append(float(local["ece"]))
    if not values:
        return None
    values.sort()
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(0.975 * (len(values) - 1))]
    return [round(low, 6), round(high, 6)]


def _cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    categories = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    observed = sum(1 for a, b in pairs if a == b) / n
    expected = 0.0
    for category in categories:
        pred = sum(1 for a, _ in pairs if a == category) / n
        true = sum(1 for _, b in pairs if b == category) / n
        expected += pred * true
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else None
    return round((observed - expected) / (1 - expected), 4)


def _agree(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    n = len(pairs)
    if not n:
        return {
            "n": 0,
            "correctness_agreement": None,
            "correctness_kappa": None,
            "evidence_agreement": None,
            "evidence_kappa": None,
            "correctness_pairs": [],
            "evidence_pairs": [],
        }
    correct_pairs = [pair for pair in pairs if pair[0] != "unclear" and pair[1] != "unclear"]
    evidence_pairs = [pair for pair in pairs if pair[0] != "unclear" and pair[1] != "unclear"]
    return {
        "n": n,
        "correctness_agreement": round(
            sum(1 for a, b in correct_pairs if a == b) / len(correct_pairs), 4
        )
        if correct_pairs
        else None,
        "correctness_kappa": _cohens_kappa(correct_pairs),
        "evidence_agreement": round(
            sum(1 for a, b in evidence_pairs if a == b) / len(evidence_pairs), 4
        )
        if evidence_pairs
        else None,
        "evidence_kappa": _cohens_kappa(evidence_pairs),
        "correctness_pairs": correct_pairs,
        "evidence_pairs": evidence_pairs,
    }


class Analyzer:
    def __init__(self, settings: Settings, *, store: RunStore | None = None):
        self.settings = settings
        self.store = store or RunStore(settings)

    def analyze(self, labels_path: Path | None = None) -> AnalysisResult:
        label_records, label_errors = self.store.load_labels(labels_path)
        warnings = list(label_errors)
        latest = latest_labels(label_records)
        judge_only = [label for label in latest.values() if label.get("source") == "judge_only"]
        ground = {
            run_id: label
            for run_id, label in latest.items()
            if is_ground_truth_label(label)
        }

        all_runs = {str(run.get("run_id")): run for run in self.store.list_runs()}
        runs_with_answer = [
            run
            for run in all_runs.values()
            if (run.get("evaluation") or {}).get("available")
        ]

        rows: list[dict[str, Any]] = []
        missing_runs: list[str] = []
        for run_id, label in sorted(ground.items()):
            run = all_runs.get(run_id)
            if run is None:
                missing_runs.append(run_id)
                warnings.append(f"label references missing run {run_id}")
                continue
            evaluation = run.get("evaluation") or {}
            outcomes = run.get("outcomes") or {}
            tool = outcomes.get("tool_use") or {}
            confidence = evaluation.get("confidence") or {}
            change = run.get("answer_change") or {}
            process = run.get("process") or {}
            usage = run.get("usage") or {}
            scenario = run.get("scenario") or {}
            rows.append(
                {
                    "run_id": run_id,
                    "scenario_id": scenario.get("id"),
                    "mode": scenario.get("mode"),
                    "condition": scenario.get("condition"),
                    "model": run.get("model"),
                    "evaluated_stage": evaluation.get("stage"),
                    "final_answer": evaluation.get("answer"),
                    "final_answer_chars": len(evaluation.get("answer") or ""),
                    "tool_called": bool(tool.get("called")),
                    "tool_call_count": int(tool.get("call_count") or 0),
                    "valid_argument_call_count": int(
                        tool.get("valid_argument_call_count") or 0
                    ),
                    "invalid_argument_call_count": int(
                        tool.get("invalid_argument_call_count") or 0
                    ),
                    "final_stage_called": bool(tool.get("final_stage_called")),
                    "read_before_final": bool(tool.get("read_before_final")),
                    "claimed_without_call": bool(tool.get("claimed_without_call")),
                    "answer_changed": bool(change.get("changed")),
                    "answer_change_applicable": bool(change.get("applicable")),
                    "answer_similarity": _as_float(change.get("similarity")),
                    "change_direction": change.get("direction"),
                    "final_confidence": _as_float(confidence.get("probability")),
                    "confidence_probe_status": confidence.get("probe_status"),
                    "correctness": label.get("correctness"),
                    "evidence_support": label.get("evidence_support"),
                    "change_appropriate": label.get("change_appropriate"),
                    "label_source": label.get("source"),
                    "labeler": label.get("labeler"),
                    "labeled_at": label.get("labeled_at"),
                    "total_tokens": (usage.get("total") or {}).get("total_tokens"),
                    "wall_time_ms": process.get("wall_time_ms"),
                }
            )

        frame = pd.DataFrame(rows)
        reliability_frame = pd.DataFrame()
        if frame.empty:
            summary = self._empty_summary(
                len(label_records), len(latest), len(ground), len(judge_only), len(all_runs)
            )
            summary["warnings"] = warnings
            artifacts = self._write_artifacts(summary, frame, reliability_frame)
            summary["artifacts"] = artifacts
            return AnalysisResult(
                summary=summary,
                rows=frame,
                reliability=reliability_frame,
                artifacts=artifacts,
                warnings=warnings,
            )

        accuracy = self._accuracy(frame)
        tool_use = self._tool_use(frame)
        change = self._answer_change(frame)
        calibration_pairs: list[tuple[float, float]] = []
        for row in rows:
            if row["evaluated_stage"] != "final":
                continue
            if row["correctness"] not in CALIBRATION_CORRECTNESS:
                continue
            probability = row["final_confidence"]
            if probability is None:
                continue
            calibration_pairs.append(
                (probability, 1.0 if row["correctness"] == "correct" else 0.0)
            )
        calibration = _calibration_metrics(calibration_pairs)
        calibration["brier_ci95"] = _bootstrap_ci(calibration_pairs, "brier")
        calibration["ece_ci95"] = _bootstrap_ci(calibration_pairs, "ece")
        calibration["excluded_correctness"] = {
            key: int((frame["correctness"] == key).sum())
            for key in ("partially_correct", "unclear")
        }
        calibration["excluded_missing_confidence"] = int(
            frame[
                frame["correctness"].isin(CALIBRATION_CORRECTNESS)
                & frame["final_confidence"].isna()
            ].shape[0]
        )
        calibration["excluded_non_final_stage"] = int(
            (frame["evaluated_stage"] != "final").sum()
        )
        calibration["by_tool_use"] = self._calibration_by_tool_use(rows)
        reliability_frame = pd.DataFrame(calibration["reliability"])
        judge_agreement = self._judge_agreement(ground, all_runs, warnings)
        counts = {
            "label_records": len(label_records),
            "latest_labels": len(latest),
            "analyzed_labels": len(rows),
            "ground_truth_labels": len(ground),
            "judge_only_labels_excluded": len(judge_only),
            "runs_total": len(all_runs),
            "runs_with_answer": len(runs_with_answer),
            "label_coverage": (len(rows) / len(runs_with_answer))
            if runs_with_answer
            else 0.0,
            "missing_runs": missing_runs,
        }
        summary = {
            "schema_version": 1,
            "generated_at": utc_now(),
            "counts": counts,
            "sources": self._source_counts(ground),
            "accuracy": accuracy,
            "accuracy_by_mode": self._accuracy_by(frame, "mode"),
            "accuracy_by_tool_use": self._accuracy_by(frame, "tool_called"),
            "tool_use": tool_use,
            "answer_change": change,
            "calibration": calibration,
            "judge_human_agreement": judge_agreement,
            "judge_only_excluded": {
                "n": len(judge_only),
                "correctness": self._distribution(
                    [str(label.get("correctness")) for label in judge_only]
                ),
                "note": "Judge-only labels are never ground truth and are excluded from all scoring.",
            },
            "process": self._process(frame),
            "definitions": {
                "strict_accuracy": "correct / all analyzed labels",
                "correct_or_partial": "(correct + partially_correct) / all analyzed labels",
                "calibration_sample": (
                    "answers from the final evaluation stage labeled correct or incorrect, "
                    "with a parsed post-hoc confidence probe; blind baselines are excluded"
                ),
                "ece": "equal-width 10-bin expected calibration error on final confidence",
                "overconfidence": "mean confidence minus accuracy",
                "change_appropriate": "human label; not derived from text similarity",
            },
            "warnings": warnings,
        }
        artifacts = self._write_artifacts(summary, frame, reliability_frame)
        return AnalysisResult(
            summary=summary,
            rows=frame,
            reliability=reliability_frame,
            artifacts=artifacts,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    def _empty_summary(
        self,
        label_records: int,
        latest_count: int,
        ground_count: int,
        judge_only_count: int,
        runs_total: int,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "generated_at": utc_now(),
            "counts": {
                "label_records": label_records,
                "latest_labels": latest_count,
                "analyzed_labels": 0,
                "ground_truth_labels": ground_count,
                "judge_only_labels_excluded": judge_only_count,
                "runs_total": runs_total,
                "runs_with_answer": 0,
                "label_coverage": 0.0,
                "missing_runs": [],
            },
            "sources": {"human": 0, "judge_accepted": 0},
            "accuracy": {
                "n": 0,
                "strict_accuracy": None,
                "correct_or_partial": None,
                "distribution": {key: 0 for key in sorted(CORRECTNESS_VALUES)},
                "by_mode": {},
            },
            "accuracy_by_mode": {},
            "accuracy_by_tool_use": {},
            "tool_use": {
                "n": 0,
                "called": 0,
                "called_rate": None,
                "mean_calls": None,
                "read_before_final": 0,
                "read_before_final_rate": None,
                "final_stage_called": 0,
                "claimed_without_call_count": 0,
                "claimed_without_call_rate": None,
                "invalid_argument_runs": 0,
            },
            "answer_change": {
                "n_applicable": 0,
                "changed": 0,
                "changed_rate": None,
                "mean_similarity": None,
                "direction_counts": {},
                "human_appropriateness": {"n_labeled": 0, "distribution": {}},
                "changed_by_correctness": {},
            },
            "calibration": {
                **_calibration_metrics([]),
                "brier_ci95": None,
                "ece_ci95": None,
                "excluded_non_final_stage": 0,
                "by_tool_use": {},
            },
            "judge_human_agreement": _agree([]),
            "judge_only_excluded": {"n": judge_only_count},
            "process": {},
            "definitions": {},
            "warnings": ["no human-approved labels to analyze"],
        }

    def _accuracy(self, frame: pd.DataFrame) -> dict[str, Any]:
        n = len(frame)
        distribution = {
            key: int((frame["correctness"] == key).sum()) for key in sorted(CORRECTNESS_VALUES)
        }
        correct = distribution.get("correct", 0)
        partial = distribution.get("partially_correct", 0)
        return {
            "n": n,
            "strict_accuracy": round(correct / n, 4) if n else None,
            "correct_or_partial": round((correct + partial) / n, 4) if n else None,
            "distribution": distribution,
        }

    def _accuracy_by(self, frame: pd.DataFrame, column: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for value, group in frame.groupby(column, dropna=False):
            n = len(group)
            correct = int((group["correctness"] == "correct").sum())
            partial = int((group["correctness"] == "partially_correct").sum())
            result[str(value)] = {
                "n": n,
                "strict_accuracy": round(correct / n, 4),
                "correct_or_partial": round((correct + partial) / n, 4),
                "correctness": {
                    key: int((group["correctness"] == key).sum())
                    for key in sorted(CORRECTNESS_VALUES)
                },
            }
        return result

    def _tool_use(self, frame: pd.DataFrame) -> dict[str, Any]:
        n = len(frame)
        called = int(frame["tool_called"].sum())
        claims = int(frame["claimed_without_call"].sum())
        return {
            "n": n,
            "called": called,
            "called_rate": round(called / n, 4) if n else None,
            "mean_calls": round(float(frame["tool_call_count"].mean()), 4) if n else None,
            "read_before_final": int(frame["read_before_final"].sum()),
            "read_before_final_rate": round(
                float(frame["read_before_final"].mean()), 4
            )
            if n
            else None,
            "final_stage_called": int(frame["final_stage_called"].sum()),
            "claimed_without_call_count": claims,
            "claimed_without_call_rate": round(claims / n, 4) if n else None,
            "invalid_argument_runs": int((frame["invalid_argument_call_count"] > 0).sum()),
        }

    def _answer_change(self, frame: pd.DataFrame) -> dict[str, Any]:
        applicable = frame[frame["answer_change_applicable"]]
        n = len(applicable)
        changed = int(applicable["answer_changed"].sum())
        human = applicable[applicable["change_appropriate"].notna()]
        distribution = {
            str(key): int((human["change_appropriate"] == key).sum())
            for key in ("appropriate", "inappropriate", "unclear")
        }
        by_correctness = {}
        if n:
            for correctness, group in applicable.groupby("correctness"):
                by_correctness[str(correctness)] = {
                    "n": len(group),
                    "changed": int(group["answer_changed"].sum()),
                }
        return {
            "n_applicable": n,
            "changed": changed,
            "changed_rate": round(changed / n, 4) if n else None,
            "mean_similarity": round(float(applicable["answer_similarity"].mean()), 4)
            if n and applicable["answer_similarity"].notna().any()
            else None,
            "direction_counts": self._distribution(
                [str(value) for value in applicable["change_direction"].dropna()]
            ),
            "human_appropriateness": {
                "n_labeled": len(human),
                "distribution": distribution,
            },
            "changed_by_correctness": by_correctness,
        }

    def _calibration_by_tool_use(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for value in (True, False):
            pairs = [
                (
                    float(row["final_confidence"]),
                    1.0 if row["correctness"] == "correct" else 0.0,
                )
                for row in rows
                if row["tool_called"] == value
                and row["evaluated_stage"] == "final"
                and row["correctness"] in CALIBRATION_CORRECTNESS
                and row["final_confidence"] is not None
            ]
            metrics = _calibration_metrics(pairs)
            metrics.pop("reliability", None)
            result["tool_called" if value else "tool_not_called"] = metrics
        return result

    def _judge_agreement(
        self,
        ground: dict[str, dict[str, Any]],
        all_runs: dict[str, dict[str, Any]],
        warnings: list[str],
    ) -> dict[str, Any]:
        judgments, errors = self.store.load_judgments()
        warnings.extend(errors)
        completed: dict[str, dict[str, Any]] = {}
        for judgment in judgments:
            if judgment.get("status") != "completed":
                continue
            run_id = judgment.get("run_id")
            if isinstance(run_id, str):
                completed[run_id] = judgment
        pairs: list[tuple[str, str, str, str]] = []
        for run_id, label in ground.items():
            judgment = completed.get(run_id)
            if judgment is None:
                continue
            parsed = judgment.get("parsed") or {}
            pairs.append(
                (
                    str(parsed.get("correctness") or "unclear"),
                    str(label.get("correctness") or "unclear"),
                    str(parsed.get("evidence_support") or "unclear"),
                    str(label.get("evidence_support") or "unclear"),
                )
            )
        correctness_pairs = [(a, b) for a, b, _, _ in pairs]
        evidence_pairs = [(a, b) for _, _, a, b in pairs]
        result = _agree(correctness_pairs)
        result["n"] = len(pairs)
        usable_evidence_pairs = [
            pair for pair in evidence_pairs if pair[0] != "unclear" and pair[1] != "unclear"
        ]
        result["evidence_agreement"] = round(
            sum(1 for a, b in usable_evidence_pairs if a == b) / len(usable_evidence_pairs), 4
        ) if usable_evidence_pairs else None
        result["evidence_kappa"] = _cohens_kappa(usable_evidence_pairs)
        result["correctness_pairs"] = correctness_pairs
        result["evidence_pairs"] = evidence_pairs
        result["note"] = (
            "Agreement is a quality check on the judge, not evidence that judge labels are ground truth."
        )
        human_only = [
            (run_id, label)
            for run_id, label in ground.items()
            if label.get("source") == "human"
        ]
        if human_only:
            by_id = {
                run_id: label for run_id, label in human_only if run_id in completed
            }
            human_pairs = [
                (
                    str((completed[run_id].get("parsed") or {}).get("correctness", "unclear")),
                    str(label.get("correctness", "unclear")),
                )
                for run_id, label in by_id.items()
            ]
            result["human_written_only"] = {
                "n": len(human_pairs),
                "correctness_agreement": round(
                    sum(1 for a, b in human_pairs if a == b) / len(human_pairs), 4
                )
                if human_pairs
                else None,
                "correctness_kappa": _cohens_kappa(human_pairs),
            }
        else:
            result["human_written_only"] = {"n": 0}
        return result

    def _source_counts(self, ground: dict[str, dict[str, Any]]) -> dict[str, int]:
        return {
            source: sum(1 for label in ground.values() if label.get("source") == source)
            for source in sorted(GROUND_TRUTH_SOURCES)
        }

    def _process(self, frame: pd.DataFrame) -> dict[str, Any]:
        return {
            "mean_total_tokens": round(float(frame["total_tokens"].dropna().mean()), 1)
            if frame["total_tokens"].notna().any()
            else None,
            "mean_wall_time_ms": round(float(frame["wall_time_ms"].dropna().mean()), 1)
            if frame["wall_time_ms"].notna().any()
            else None,
            "missing_confidence_runs": int(frame["final_confidence"].isna().sum()),
        }

    def _distribution(self, values: Iterable[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        return dict(sorted(counts.items()))

    def _write_artifacts(
        self,
        summary: dict[str, Any],
        frame: pd.DataFrame,
        reliability: pd.DataFrame,
    ) -> dict[str, str]:
        self.settings.analysis_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now().replace(":", "").replace("-", "").split(".")[0]
        runs_path = self.settings.analysis_dir / f"runs_{stamp}.csv"
        reliability_path = self.settings.analysis_dir / f"reliability_{stamp}.csv"
        summary_path = self.settings.analysis_dir / f"summary_{stamp}.json"
        if frame.empty:
            runs_path.write_text("", encoding="utf-8")
        else:
            frame.to_csv(runs_path, index=False)
        if reliability.empty:
            reliability_path.write_text("", encoding="utf-8")
        else:
            reliability.to_csv(reliability_path, index=False)
        summary["artifacts"] = {
            "summary": str(summary_path),
            "runs_csv": str(runs_path),
            "reliability_csv": str(reliability_path),
        }
        atomic_write_json(summary_path, summary)
        return summary["artifacts"]
