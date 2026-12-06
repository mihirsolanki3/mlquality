"""Side-by-side comparison of multiple machine learning models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from mlquality.evaluation.classification import evaluate_classification
from mlquality.evaluation.cross_validation import run_cross_validation
from mlquality.evaluation.regression import evaluate_regression
from mlquality.evaluation.roc_auc import extract_model_scores
from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    infer_task_type,
    to_serializable,
    validate_features_and_target,
    validate_models_dict,
)

LOWER_IS_BETTER_METRICS = {"mae", "mse", "rmse", "log_loss"}


@dataclass
class ComparisonResult(BaseResult):
    """Structured multi-model comparison table and ranking."""

    task: str
    mode: str
    scoring: str
    cv_folds: int | None
    table: pd.DataFrame
    best_model: str
    per_model_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the ranked comparison DataFrame."""
        return self.table.copy()

    def to_dict(self) -> dict[str, Any]:
        """Convert model comparison result into a serializable dictionary."""
        return to_serializable(
            {
                "task": self.task,
                "mode": self.mode,
                "scoring": self.scoring,
                "cv_folds": self.cv_folds,
                "best_model": self.best_model,
                "results": self.table,
                "per_model_details": self.per_model_details,
                "notes": self.notes,
            }
        )

    def save_report(
        self,
        output_path: str | Path,
        *,
        format: Literal["html", "json", "markdown", "pdf"] | None = None,
        include_plots: bool = True,
    ) -> Path:
        """Save the comparison report to disk."""
        from mlquality.reporting.model_report import save_model_report

        return save_model_report(
            self,
            output_path,
            format=format,
            include_plots=include_plots,
        )

    def summary(self) -> str:
        """Format the ranked comparison table into readable text."""
        mode_label = (
            f"{self.cv_folds}-fold CV" if self.mode == "cross_validation" else "holdout"
        )
        lines = [
            f"Model Comparison ({self.task}, {mode_label}, ranked by '{self.scoring}')",
            "-" * 60,
            self.table.to_string(index=False),
            f"\nTop model: {self.best_model}",
        ]
        for note in self.notes:
            lines.append(f"Note: {note}")
        return "\n".join(lines)


class ModelComparison:
    """Compare multiple ML models cleanly via cross-validation or holdout evaluation."""

    def __init__(
        self,
        models: Mapping[str, Any],
        *,
        task: str | None = None,
    ) -> None:
        self.models = validate_models_dict(models)
        self.task = task

    @staticmethod
    def _rank_dataframe(df: pd.DataFrame, sort_col: str) -> pd.DataFrame:
        ascending = sort_col.lower() in LOWER_IS_BETTER_METRICS
        if sort_col not in df.columns:
            return df.reset_index(drop=True)
        return df.sort_values(
            by=sort_col,
            ascending=ascending,
            na_position="last",
        ).reset_index(drop=True)

    def compare(
        self,
        X: Any,
        y: Any,
        *,
        scoring: str = "f1",
        cv: int = 5,
        metrics: Sequence[str] | None = None,
        n_jobs: int | None = None,
        random_state: int | None = 42,
    ) -> ComparisonResult:
        """Compare models using k-fold cross-validation on training/development data.

        This method clones and fits each estimator per fold on ``(X, y)`` so
        holdout test data remains completely untouched.
        """
        X_val, y_val = validate_features_and_target(X, y)
        assert y_val is not None

        first_model = next(iter(self.models.values()))
        resolved_task = infer_task_type(y_val, model=first_model, task=self.task)

        if resolved_task == "classification":
            default_metrics = ["accuracy", "precision", "recall", "f1"]
            rank_metric = scoring
        else:
            default_metrics = ["mae", "mse", "rmse", "r2"]
            rank_metric = "r2" if scoring == "f1" else scoring

        requested_metrics = list(metrics) if metrics is not None else default_metrics
        if rank_metric not in requested_metrics:
            requested_metrics.append(rank_metric)

        rows: list[dict[str, Any]] = []
        per_model_details: dict[str, dict[str, Any]] = {}
        notes: list[str] = []

        for model_name, estimator in self.models.items():
            cv_res = run_cross_validation(
                estimator,
                X_val,
                y_val,
                cv=cv,
                scoring=requested_metrics,
                task=resolved_task,
                return_train_score=True,
                n_jobs=n_jobs,
                random_state=random_state,
            )
            row: dict[str, Any] = {"Model": model_name}
            for metric in requested_metrics:
                mean_val = cv_res.test_scores_mean[metric]
                std_val = cv_res.test_scores_std[metric]
                row[metric] = None if pd.isna(mean_val) else round(mean_val, 4)
                row[f"{metric}_std"] = None if pd.isna(std_val) else round(std_val, 4)
            rows.append(row)
            per_model_details[model_name] = cv_res.to_dict()
            for note in cv_res.notes:
                if note not in notes:
                    notes.append(note)

        # Keep clean primary metric columns first, then std columns if useful
        df = pd.DataFrame(rows)
        df = self._rank_dataframe(df, rank_metric)
        best_model = str(df.iloc[0]["Model"])

        return ComparisonResult(
            task=resolved_task,
            mode="cross_validation",
            scoring=rank_metric,
            cv_folds=cv if isinstance(cv, int) else None,
            table=df,
            best_model=best_model,
            per_model_details=per_model_details,
            notes=notes,
        )

    def evaluate_on_holdout(
        self,
        X_test: Any,
        y_test: Any,
        *,
        scoring: str | None = None,
    ) -> ComparisonResult:
        """Compare already-trained models on a holdout evaluation dataset."""
        X_te, y_te = validate_features_and_target(X_test, y_test)
        assert y_te is not None

        first_model = next(iter(self.models.values()))
        resolved_task = infer_task_type(y_te, model=first_model, task=self.task)
        rank_metric = scoring or ("f1" if resolved_task == "classification" else "r2")

        rows: list[dict[str, Any]] = []
        per_model_details: dict[str, dict[str, Any]] = {}
        for model_name, estimator in self.models.items():
            try:
                y_pred = estimator.predict(X_te)
            except Exception as exc:
                raise ConfigurationError(
                    f"Model '{model_name}' could not predict on X_test (ensure it is fitted): {exc}"
                ) from exc

            row: dict[str, Any]
            if resolved_task == "classification":
                y_proba, y_score, score_src = extract_model_scores(estimator, X_te)
                cls_res, _ = evaluate_classification(
                    y_te,
                    y_pred,
                    y_proba=y_proba,
                    y_score=y_score,
                    model=estimator,
                    score_source=score_src,
                )
                row = {
                    "Model": model_name,
                    "accuracy": round(cls_res.accuracy, 4),
                    "precision": round(cls_res.precision, 4),
                    "recall": round(cls_res.recall, 4),
                    "f1": round(cls_res.f1, 4),
                    "roc_auc": (
                        round(cls_res.roc_auc, 4)
                        if cls_res.roc_auc is not None
                        else None
                    ),
                }
                per_model_details[model_name] = cls_res.to_dict()
            else:
                reg_res = evaluate_regression(y_te, y_pred)
                row = {
                    "Model": model_name,
                    "mae": round(reg_res.mae, 4),
                    "mse": round(reg_res.mse, 4),
                    "rmse": round(reg_res.rmse, 4),
                    "r2": round(reg_res.r2, 4),
                }
                per_model_details[model_name] = reg_res.to_dict()
            rows.append(row)

        df = self._rank_dataframe(pd.DataFrame(rows), rank_metric)
        best_model = str(df.iloc[0]["Model"])
        return ComparisonResult(
            task=resolved_task,
            mode="holdout",
            scoring=rank_metric,
            cv_folds=None,
            table=df,
            best_model=best_model,
            per_model_details=per_model_details,
        )
