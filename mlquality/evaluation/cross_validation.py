"""Cross-validation utilities built on scikit-learn."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from mlquality.utils.exceptions import ConfigurationError, ModelEvaluationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    TaskType,
    infer_task_type,
    to_serializable,
    validate_features_and_target,
)

REGRESSION_SCORER_ALIASES: dict[str, tuple[str, bool]] = {
    # alias -> (sklearn_scorer_name, negate_for_display)
    "mae": ("neg_mean_absolute_error", True),
    "neg_mean_absolute_error": ("neg_mean_absolute_error", True),
    "mse": ("neg_mean_squared_error", True),
    "neg_mean_squared_error": ("neg_mean_squared_error", True),
    "rmse": ("neg_root_mean_squared_error", True),
    "neg_root_mean_squared_error": ("neg_root_mean_squared_error", True),
    "r2": ("r2", False),
}


def resolve_scoring_spec(
    scoring: str | Sequence[str] | Mapping[str, Any] | None,
    *,
    task: TaskType,
    is_multiclass: bool,
    model: Any | None = None,
) -> tuple[dict[str, Any], set[str], dict[str, str]]:
    """Resolve user-friendly scoring specs into sklearn scorer dicts.

    Returns ``(sklearn_scoring_dict, negate_display_keys, display_name_map)``.
    """
    negate_keys: set[str] = set()
    display_map: dict[str, str] = {}

    if scoring is None:
        if task == "classification":
            if is_multiclass:
                spec: dict[str, Any] = {
                    "accuracy": "accuracy",
                    "precision": "precision_weighted",
                    "recall": "recall_weighted",
                    "f1": "f1_weighted",
                }
            else:
                spec = {
                    "accuracy": "accuracy",
                    "precision": "precision",
                    "recall": "recall",
                    "f1": "f1",
                }
            if model is not None and (
                hasattr(model, "predict_proba") or hasattr(model, "decision_function")
            ):
                spec["roc_auc"] = "roc_auc_ovr_weighted" if is_multiclass else "roc_auc"
            return spec, negate_keys, display_map

        spec = {
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }
        negate_keys.update({"mae", "mse", "rmse"})
        return spec, negate_keys, display_map

    if isinstance(scoring, Mapping):
        return dict(scoring), negate_keys, display_map

    items = [scoring] if isinstance(scoring, str) else list(scoring)
    if not items:
        raise ConfigurationError("'scoring' sequence cannot be empty.")

    resolved: dict[str, Any] = {}
    for item in items:
        if not isinstance(item, str):
            raise ConfigurationError(
                f"Scoring entries must be strings; got {type(item).__name__}."
            )
        low = item.strip().lower()
        if task == "regression" and low in REGRESSION_SCORER_ALIASES:
            sk_name, should_negate = REGRESSION_SCORER_ALIASES[low]
            resolved[low] = sk_name
            if should_negate:
                negate_keys.add(low)
        elif task == "classification" and is_multiclass and low in (
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ):
            mapped = (
                "roc_auc_ovr_weighted" if low == "roc_auc" else f"{low}_weighted"
            )
            resolved[low] = mapped
            display_map[low] = mapped
        else:
            resolved[item] = item

    return resolved, negate_keys, display_map


@dataclass
class CrossValidationResult(BaseResult):
    """Structured result from k-fold cross-validation."""

    task: str
    cv_folds: int
    scoring: list[str]
    test_scores_mean: dict[str, float]
    test_scores_std: dict[str, float]
    train_scores_mean: dict[str, float] = field(default_factory=dict)
    train_scores_std: dict[str, float] = field(default_factory=dict)
    fold_details: dict[str, list[float]] = field(default_factory=dict)
    fit_time_mean: float = 0.0
    score_time_mean: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Return cross-validation summary metrics as a DataFrame."""
        rows = []
        for metric in self.scoring:
            row: dict[str, Any] = {
                "metric": metric,
                "cv_mean": self.test_scores_mean.get(metric),
                "cv_std": self.test_scores_std.get(metric),
            }
            if metric in self.train_scores_mean:
                row["train_mean"] = self.train_scores_mean[metric]
                row["train_std"] = self.train_scores_std[metric]
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """Convert cross-validation result into a serializable dictionary."""
        return to_serializable(
            {
                "task": self.task,
                "cv_folds": self.cv_folds,
                "scoring": self.scoring,
                "test_scores_mean": self.test_scores_mean,
                "test_scores_std": self.test_scores_std,
                "train_scores_mean": self.train_scores_mean,
                "train_scores_std": self.train_scores_std,
                "fold_details": self.fold_details,
                "fit_time_mean": round(self.fit_time_mean, 6),
                "score_time_mean": round(self.score_time_mean, 6),
                "notes": self.notes,
            }
        )

    def summary(self) -> str:
        """Format cross-validation scores into a readable table."""
        lines = [
            f"Cross-Validation ({self.cv_folds}-fold, task={self.task})",
            "----------------",
        ]
        for metric in self.scoring:
            mean = self.test_scores_mean.get(metric, float("nan"))
            std = self.test_scores_std.get(metric, float("nan"))
            train_part = ""
            if metric in self.train_scores_mean:
                t_mean = self.train_scores_mean[metric]
                train_part = f" (train={t_mean:.4f})"
            lines.append(f"  {metric:<15} {mean:.4f} +/- {std:.4f}{train_part}")
        return "\n".join(lines)


def run_cross_validation(
    model: Any,
    X: Any,
    y: Any,
    *,
    cv: int | Any = 5,
    scoring: str | Sequence[str] | Mapping[str, Any] | None = None,
    task: str | None = None,
    return_train_score: bool = True,
    n_jobs: int | None = None,
    random_state: int | None = 42,
) -> CrossValidationResult:
    """Evaluate an estimator via cross-validation on training/development data.

    Note: Cross-validation should be run on training/development data, never
    on a final holdout test set reserved for unbiased evaluation.
    """
    X_val, y_val = validate_features_and_target(X, y)
    assert y_val is not None

    resolved_task = infer_task_type(y_val, model=model, task=task)
    n_classes = int(pd.Series(y_val).nunique(dropna=True))
    is_multiclass = resolved_task == "classification" and n_classes > 2

    if isinstance(cv, int):
        if cv < 2:
            raise ConfigurationError("'cv' integer must be at least 2.")
        if resolved_task == "classification":
            cv_splitter: Any = StratifiedKFold(
                n_splits=cv, shuffle=True, random_state=random_state
            )
        else:
            cv_splitter = KFold(
                n_splits=cv, shuffle=True, random_state=random_state
            )
        cv_folds = cv
    else:
        cv_splitter = cv
        cv_folds = int(getattr(cv, "n_splits", 0) or 0)

    scoring_dict, negate_keys, display_map = resolve_scoring_spec(
        scoring,
        task=resolved_task,
        is_multiclass=is_multiclass,
        model=model,
    )

    try:
        cv_raw = cross_validate(
            model,
            X_val,
            y_val,
            cv=cv_splitter,
            scoring=scoring_dict,
            return_train_score=return_train_score,
            n_jobs=n_jobs,
            error_score=np.nan,
        )
    except Exception as exc:
        raise ModelEvaluationError(f"Cross-validation failed: {exc}") from exc

    test_means: dict[str, float] = {}
    test_stds: dict[str, float] = {}
    train_means: dict[str, float] = {}
    train_stds: dict[str, float] = {}
    fold_details: dict[str, list[float]] = {}

    metric_keys = list(scoring_dict.keys())
    for key in metric_keys:
        sign = -1.0 if key in negate_keys else 1.0
        test_arr = np.asarray(cv_raw[f"test_{key}"], dtype=float) * sign
        if np.all(np.isnan(test_arr)):
            test_means[key] = float("nan")
            test_stds[key] = float("nan")
        else:
            test_means[key] = round(float(np.nanmean(test_arr)), 6)
            test_stds[key] = round(float(np.nanstd(test_arr)), 6)
        fold_details[f"test_{key}"] = [round(float(v), 6) for v in test_arr]

        if return_train_score and f"train_{key}" in cv_raw:
            train_arr = np.asarray(cv_raw[f"train_{key}"], dtype=float) * sign
            if np.all(np.isnan(train_arr)):
                train_means[key] = float("nan")
                train_stds[key] = float("nan")
            else:
                train_means[key] = round(float(np.nanmean(train_arr)), 6)
                train_stds[key] = round(float(np.nanstd(train_arr)), 6)
            fold_details[f"train_{key}"] = [round(float(v), 6) for v in train_arr]

    if cv_folds == 0 and metric_keys:
        cv_folds = len(fold_details[f"test_{metric_keys[0]}"])

    notes: list[str] = []
    if display_map:
        notes.append(
            "Multiclass target detected; automatically applied weighted averaging for: "
            + ", ".join(f"{k}->{v}" for k, v in display_map.items())
        )

    return CrossValidationResult(
        task=resolved_task,
        cv_folds=cv_folds,
        scoring=metric_keys,
        test_scores_mean=test_means,
        test_scores_std=test_stds,
        train_scores_mean=train_means,
        train_scores_std=train_stds,
        fold_details=fold_details,
        fit_time_mean=float(np.mean(cv_raw["fit_time"])),
        score_time_mean=float(np.mean(cv_raw["score_time"])),
        notes=notes,
    )
