"""Transparent composite data-quality scoring based on explicit check results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mlquality.data.duplicates import DuplicateResult
from mlquality.data.leakage import LeakageRiskResult
from mlquality.data.missing_values import MissingValueResult
from mlquality.data.outliers import OutlierResult
from mlquality.data.validation import DataTypeValidationResult
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import to_serializable


@dataclass
class QualityScoreResult(BaseResult):
    """Transparent summary score (0-100) derived from data-quality checks."""

    overall_score: float
    grade: str
    component_scores: dict[str, float]
    deductions: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert quality score result into a serializable dictionary."""
        return to_serializable(
            {
                "overall_score": round(self.overall_score, 2),
                "grade": self.grade,
                "component_scores": {
                    k: round(v, 2) for k, v in self.component_scores.items()
                },
                "deductions": self.deductions,
            }
        )

    def summary(self) -> str:
        """Return a concise human-readable quality score breakdown."""
        lines = [
            "Data Quality Score",
            "------------------",
            f"Overall score: {self.overall_score:.1f} / 100.0 (Grade: {self.grade})",
        ]
        for name, score in self.component_scores.items():
            lines.append(f"  {name:<20} {score:.1f} / 100.0")
        if self.deductions:
            lines.append("Key findings affecting score:")
            for item in self.deductions:
                lines.append(f"  - {item}")
        return "\n".join(lines)


def _score_to_grade(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 60.0:
        return "D"
    return "F"


def compute_quality_score(
    *,
    missing_values: MissingValueResult,
    duplicates: DuplicateResult,
    outliers: OutlierResult,
    validation: DataTypeValidationResult,
    leakage: LeakageRiskResult | None = None,
) -> QualityScoreResult:
    """Compute a transparent, weighted data quality score from component checks."""
    deductions: list[str] = []

    # 1. Completeness (0 - 100)
    completeness = max(0.0, 100.0 - missing_values.overall_missing_percentage * 2.0)
    if missing_values.total_missing > 0:
        deductions.append(
            f"Missing values: {missing_values.overall_missing_percentage:.2f}% of cells missing."
        )

    # 2. Uniqueness (0 - 100)
    uniqueness = max(0.0, 100.0 - duplicates.duplicate_percentage * 2.0)
    if duplicates.duplicate_count > 0:
        deductions.append(
            f"Duplicate rows: {duplicates.duplicate_count:,} ({duplicates.duplicate_percentage:.2f}%)."
        )

    # 3. Type & consistency validity (0 - 100)
    error_count = sum(1 for issue in validation.issues if issue.severity == "error")
    warning_count = sum(1 for issue in validation.issues if issue.severity == "warning")
    info_count = sum(1 for issue in validation.issues if issue.severity == "info")
    validity_penalty = error_count * 25.0 + warning_count * 10.0 + info_count * 3.0
    validity = max(0.0, 100.0 - validity_penalty)
    if validation.columns_requiring_attention > 0:
        deductions.append(
            f"Validation/consistency: {validation.columns_requiring_attention} column(s) flagged."
        )

    # 4. Statistical outlier pressure (capped gentle weight since outliers may be valid)
    if outliers.columns_analyzed > 0 and outliers.total_rows > 0:
        avg_outlier_pct = sum(
            c.outlier_percentage for c in outliers.column_details
        ) / outliers.columns_analyzed
        outlier_score = max(50.0, 100.0 - avg_outlier_pct * 2.5)
        if outliers.total_outlier_observations > 0:
            deductions.append(
                f"Potential outliers: {outliers.total_outlier_observations:,} "
                "observations flagged for review."
            )
    else:
        outlier_score = 100.0

    # 5. Leakage & memorization screening (when target is analyzed)
    if leakage is not None and leakage.target_column is not None:
        high_risks = sum(1 for w in leakage.warnings if w.severity == "high")
        med_risks = sum(1 for w in leakage.warnings if w.severity == "medium")
        low_risks = sum(1 for w in leakage.warnings if w.severity == "low")
        leakage_score = max(
            0.0, 100.0 - (high_risks * 30.0 + med_risks * 15.0 + low_risks * 5.0)
        )
        if leakage.has_risks:
            deductions.append(
                f"Leakage heuristics: {len(leakage.warnings)} warning(s) flagged."
            )
        weights = {
            "completeness": 0.30,
            "uniqueness": 0.20,
            "validity": 0.25,
            "outlier_stability": 0.10,
            "leakage_safety": 0.15,
        }
        components = {
            "completeness": round(completeness, 2),
            "uniqueness": round(uniqueness, 2),
            "validity": round(validity, 2),
            "outlier_stability": round(outlier_score, 2),
            "leakage_safety": round(leakage_score, 2),
        }
    else:
        weights = {
            "completeness": 0.35,
            "uniqueness": 0.25,
            "validity": 0.30,
            "outlier_stability": 0.10,
        }
        components = {
            "completeness": round(completeness, 2),
            "uniqueness": round(uniqueness, 2),
            "validity": round(validity, 2),
            "outlier_stability": round(outlier_score, 2),
        }

    overall = sum(components[k] * weights[k] for k in weights)
    overall = round(max(0.0, min(100.0, overall)), 2)

    return QualityScoreResult(
        overall_score=overall,
        grade=_score_to_grade(overall),
        component_scores=components,
        deductions=deductions,
    )
