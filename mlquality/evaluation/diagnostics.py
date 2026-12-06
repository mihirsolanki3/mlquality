"""Train-test generalization gap and overfitting diagnostics.

A single train-test score difference is treated as a warning indicator, not
definitive proof of overfitting. Diagnostics combine train/validation gaps,
cross-validation variance, and optional learning curve checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

from mlquality.evaluation.cross_validation import (
    CrossValidationResult,
    run_cross_validation,
)
from mlquality.utils.exceptions import ConfigurationError, ModelEvaluationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    infer_task_type,
    to_serializable,
    validate_features_and_target,
)


@dataclass
class TrainTestComparisonResult(BaseResult):
    """Side-by-side training and test performance comparison."""

    task: str
    primary_metric: str
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    generalization_gaps: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Convert train-test comparison into a serializable dictionary."""
        return to_serializable(
            {
                "task": self.task,
                "primary_metric": self.primary_metric,
                "train_metrics": self.train_metrics,
                "test_metrics": self.test_metrics,
                "generalization_gaps": self.generalization_gaps,
            }
        )

    def summary(self) -> str:
        """Format train vs test metrics and generalization gaps."""
        lines = [
            f"Train vs Test Comparison (task={self.task})",
            "------------------------",
        ]
        for metric, train_val in self.train_metrics.items():
            test_val = self.test_metrics.get(metric, float("nan"))
            gap = self.generalization_gaps.get(metric, float("nan"))
            lines.append(
                f"  {metric:<12} train={train_val:.4f} | test={test_val:.4f} | gap={gap:+.4f}"
            )
        return "\n".join(lines)


@dataclass
class OverfittingDiagnosisResult(BaseResult):
    """Nuanced overfitting / underfitting diagnostic summary."""

    task: str
    primary_metric: str
    risk_level: str
    train_score: float
    validation_score: float
    generalization_gap: float
    cv_std: float | None = None
    learning_curve_summary: dict[str, Any] | None = None
    indicators: list[str] = field(default_factory=list)
    disclaimer: str = (
        "A train-validation score gap is a diagnostic warning indicator, not "
        "definitive proof of overfitting. Confirm using cross-validation variance, "
        "learning curves, and domain-appropriate holdout checks."
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert overfitting diagnosis into a serializable dictionary."""
        return to_serializable(
            {
                "task": self.task,
                "primary_metric": self.primary_metric,
                "risk_level": self.risk_level,
                "train_score": round(self.train_score, 6),
                "validation_score": round(self.validation_score, 6),
                "generalization_gap": round(self.generalization_gap, 6),
                "cv_std": round(self.cv_std, 6) if self.cv_std is not None else None,
                "learning_curve_summary": self.learning_curve_summary,
                "indicators": self.indicators,
                "disclaimer": self.disclaimer,
            }
        )

    def summary(self) -> str:
        """Format overfitting diagnosis into readable text."""
        lines = [
            f"Overfitting Diagnosis (risk={self.risk_level.upper()})",
            "---------------------",
            f"Metric:          {self.primary_metric}",
            f"Train score:     {self.train_score:.4f}",
            f"Validation/Test: {self.validation_score:.4f}",
            f"Score gap:       {self.generalization_gap:+.4f}",
        ]
        if self.cv_std is not None:
            lines.append(f"CV fold std:     {self.cv_std:.4f}")
        for note in self.indicators:
            lines.append(f"  - {note}")
        lines.append(f"Note: {self.disclaimer}")
        return "\n".join(lines)


def _compute_core_score_dict(
    y_true: Any,
    y_pred: Any,
    *,
    task: str,
) -> dict[str, float]:
    if task == "classification":
        n_classes = int(pd.Series(y_true).dropna().nunique())
        avg: Literal["binary", "weighted"] = "binary" if n_classes <= 2 else "weighted"
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "f1": round(
                float(np.asarray(f1_score(y_true, y_pred, average=avg, zero_division=0)).item()),
                6,
            ),
        }

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 6),
        "rmse": round(float(np.sqrt(mse)), 6),
    }


def compare_train_test(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    task: str | None = None,
) -> TrainTestComparisonResult:
    """Compare fitted model performance on training data vs holdout test data."""
    X_tr, y_tr = validate_features_and_target(X_train, y_train)
    X_te, y_te = validate_features_and_target(X_test, y_test)
    assert y_tr is not None and y_te is not None

    resolved_task = infer_task_type(y_te, model=model, task=task)
    try:
        y_tr_pred = model.predict(X_tr)
        y_te_pred = model.predict(X_te)
    except Exception as exc:
        raise ModelEvaluationError(
            f"Failed to compute train/test predictions: {exc}"
        ) from exc

    train_scores = _compute_core_score_dict(y_tr, y_tr_pred, task=resolved_task)
    test_scores = _compute_core_score_dict(y_te, y_te_pred, task=resolved_task)

    gaps: dict[str, float] = {}
    for key in train_scores:
        if key == "rmse":
            # For error metrics, positive gap means test error is larger than train error
            gaps[key] = round(test_scores[key] - train_scores[key], 6)
        else:
            # For higher-is-better metrics, positive gap means train exceeds test
            gaps[key] = round(train_scores[key] - test_scores[key], 6)

    primary = "f1" if resolved_task == "classification" else "r2"
    return TrainTestComparisonResult(
        task=resolved_task,
        primary_metric=primary,
        train_metrics=train_scores,
        test_metrics=test_scores,
        generalization_gaps=gaps,
    )


def diagnose_overfitting(
    *,
    train_test: TrainTestComparisonResult | None = None,
    cv_result: CrossValidationResult | None = None,
    model: Any | None = None,
    X_train: Any | None = None,
    y_train: Any | None = None,
    include_learning_curve: bool = False,
    cv: int = 5,
    moderate_gap_threshold: float = 0.05,
    high_gap_threshold: float = 0.12,
) -> OverfittingDiagnosisResult:
    """Synthesize train/validation gap, CV variance, and optional learning curve."""
    if train_test is None and cv_result is None:
        if model is None or X_train is None or y_train is None:
            raise ConfigurationError(
                "Provide either 'train_test', 'cv_result', or (model, X_train, y_train)."
            )
        cv_result = run_cross_validation(
            model, X_train, y_train, cv=cv, return_train_score=True
        )

    if cv_result is not None and cv_result.train_scores_mean:
        task = cv_result.task
        primary = "f1" if task == "classification" else "r2"
        if primary not in cv_result.test_scores_mean:
            primary = cv_result.scoring[0]
        train_score = cv_result.train_scores_mean[primary]
        val_score = cv_result.test_scores_mean[primary]
        cv_std = cv_result.test_scores_std.get(primary)
        gap = (
            val_score - train_score
            if primary in ("mae", "mse", "rmse")
            else train_score - val_score
        )
    elif train_test is not None:
        task = train_test.task
        primary = train_test.primary_metric
        train_score = train_test.train_metrics[primary]
        val_score = train_test.test_metrics[primary]
        gap = train_test.generalization_gaps[primary]
        cv_std = None
    else:
        raise ConfigurationError(
            "Unable to diagnose overfitting without training and validation scores."
        )

    indicators: list[str] = []
    if gap >= high_gap_threshold:
        risk = "high"
        indicators.append(
            f"Large train-validation gap ({gap:+.4f} >= {high_gap_threshold:.2f}) "
            "suggests potential overfitting."
        )
    elif gap >= moderate_gap_threshold:
        risk = "moderate"
        indicators.append(
            f"Moderate train-validation gap ({gap:+.4f}) warrants regularization or more validation data."
        )
    else:
        risk = "low"
        indicators.append(
            f"Train-validation gap ({gap:+.4f}) is small."
        )

    if val_score < 0.55 and primary in ("accuracy", "f1", "r2"):
        indicators.append(
            f"Low validation score ({val_score:.4f}) alongside current gap "
            "may indicate underfitting or feature limitations."
        )

    if cv_std is not None and cv_std >= 0.05:
        indicators.append(
            f"Elevated CV fold standard deviation ({cv_std:.4f}) indicates sensitivity to data splits."
        )
        if risk == "low":
            risk = "moderate"

    lc_summary: dict[str, Any] | None = None
    if include_learning_curve and model is not None and X_train is not None and y_train is not None:
        scoring_name = "f1_weighted" if task == "classification" else "r2"
        sizes, tr_scores, val_scores = learning_curve(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring_name,
            train_sizes=np.linspace(0.3, 1.0, 4),
        )
        lc_summary = {
            "train_sizes": [int(s) for s in sizes],
            "train_scores_mean": [round(float(x), 4) for x in np.nanmean(tr_scores, axis=1)],
            "val_scores_mean": [round(float(x), 4) for x in np.nanmean(val_scores, axis=1)],
        }

    return OverfittingDiagnosisResult(
        task=task,
        primary_metric=primary,
        risk_level=risk,
        train_score=train_score,
        validation_score=val_score,
        generalization_gap=gap,
        cv_std=cv_std,
        learning_curve_summary=lc_summary,
        indicators=indicators,
    )
