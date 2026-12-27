"""Model Evaluation Toolkit: unified simple and advanced APIs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlquality.evaluation.classification import (
    ClassificationMetricsResult,
    ThresholdAnalysisResult,
    analyze_thresholds,
    evaluate_classification,
)
from mlquality.evaluation.comparison import ComparisonResult, ModelComparison
from mlquality.evaluation.confusion_matrix import (
    ConfusionMatrixResult,
    compute_confusion_matrix,
)
from mlquality.evaluation.cross_validation import (
    CrossValidationResult,
    run_cross_validation,
)
from mlquality.evaluation.diagnostics import (
    OverfittingDiagnosisResult,
    TrainTestComparisonResult,
    compare_train_test,
    diagnose_overfitting,
)
from mlquality.evaluation.regression import RegressionMetricsResult, evaluate_regression
from mlquality.evaluation.roc_auc import (
    RocAucResult,
    compute_roc_auc,
    extract_model_scores,
)
from mlquality.utils.exceptions import ModelEvaluationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    infer_task_type,
    to_serializable,
    validate_features_and_target,
)


@dataclass
class EvaluationConfig:
    """Configuration options for :class:`ModelEvaluator`."""

    task: Literal["classification", "regression"] | None = None
    average: Literal["binary", "micro", "macro", "weighted"] | None = None
    pos_label: Any | None = None
    labels: Sequence[Any] | None = None
    confusion_matrix_normalize: Literal["true", "pred", "all"] | None = None
    thresholds: Sequence[float] | None = None


@dataclass
class EvaluationResult(BaseResult):
    """Structured result returned by :meth:`ModelEvaluator.evaluate`."""

    task: str
    model_name: str
    n_samples: int
    classification_result: ClassificationMetricsResult | None = None
    regression_result: RegressionMetricsResult | None = None
    confusion_matrix_result: ConfusionMatrixResult | None = None
    roc_auc_result: RocAucResult | None = None
    threshold_result: ThresholdAnalysisResult | None = None
    train_test_result: TrainTestComparisonResult | None = None
    overfitting_result: OverfittingDiagnosisResult | None = None
    y_true: np.ndarray | None = field(default=None, repr=False)
    y_pred: np.ndarray | None = field(default=None, repr=False)

    def metrics(self) -> ClassificationMetricsResult | RegressionMetricsResult:
        """Return classification or regression metrics result."""
        if self.task == "classification" and self.classification_result is not None:
            return self.classification_result
        if self.task == "regression" and self.regression_result is not None:
            return self.regression_result
        raise ModelEvaluationError("Evaluation metrics are not available.")

    def confusion_matrix(self) -> ConfusionMatrixResult:
        """Return confusion matrix result for classification evaluations."""
        if self.confusion_matrix_result is None:
            raise ModelEvaluationError(
                "Confusion matrix is only available for classification evaluations."
            )
        return self.confusion_matrix_result

    def roc_auc(self) -> RocAucResult:
        """Return ROC-AUC analysis result for classification evaluations."""
        if self.roc_auc_result is None:
            raise ModelEvaluationError(
                "ROC-AUC analysis is only available for classification evaluations."
            )
        return self.roc_auc_result

    def classification_report(self) -> pd.DataFrame:
        """Return class-wise classification report as a DataFrame."""
        if self.classification_result is None:
            raise ModelEvaluationError(
                "Classification report is only available for classification evaluations."
            )
        return self.classification_result.to_dataframe()

    def threshold_analysis(self) -> ThresholdAnalysisResult:
        """Return threshold sweep metrics for binary classification when probabilities exist."""
        if self.threshold_result is None:
            raise ModelEvaluationError(
                "Threshold analysis requires a binary classifier with probability estimates."
            )
        return self.threshold_result

    def train_test_comparison(self) -> TrainTestComparisonResult | None:
        """Return train-test comparison if training data was supplied."""
        return self.train_test_result

    def overfitting_diagnosis(self) -> OverfittingDiagnosisResult | None:
        """Return overfitting diagnosis if training data was supplied."""
        return self.overfitting_result

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete evaluation result to a dictionary."""
        return to_serializable(
            {
                "task": self.task,
                "model_name": self.model_name,
                "n_samples": self.n_samples,
                "metrics": self.metrics().to_dict(),
                "confusion_matrix": (
                    self.confusion_matrix_result.to_dict()
                    if self.confusion_matrix_result is not None
                    else None
                ),
                "roc_auc": (
                    self.roc_auc_result.to_dict()
                    if self.roc_auc_result is not None
                    else None
                ),
                "threshold_analysis": (
                    self.threshold_result.to_dict()
                    if self.threshold_result is not None
                    else None
                ),
                "train_test_comparison": (
                    self.train_test_result.to_dict()
                    if self.train_test_result is not None
                    else None
                ),
                "overfitting_diagnosis": (
                    self.overfitting_result.to_dict()
                    if self.overfitting_result is not None
                    else None
                ),
            }
        )

    def to_markdown(self) -> str:
        """Render the evaluation report as Markdown."""
        from mlquality.reporting.model_report import render_model_report

        return str(render_model_report(self, format="markdown"))

    def to_html(self, *, include_plots: bool = True) -> str:
        """Render the evaluation report as a self-contained HTML document."""
        from mlquality.reporting.model_report import render_model_report

        return str(
            render_model_report(self, format="html", include_plots=include_plots)
        )

    def to_pdf(self, output_path: str | Path, *, include_plots: bool = True) -> Path:
        """Export the evaluation report to a PDF file and return its path."""
        from mlquality.reporting.model_report import render_model_report

        res = render_model_report(
            self,
            format="pdf",
            output_path=output_path,
            include_plots=include_plots,
        )
        return Path(res)

    def save_report(
        self,
        output_path: str | Path,
        *,
        format: Literal["html", "json", "markdown", "pdf"] | None = None,
        include_plots: bool = True,
    ) -> Path:
        """Save the model evaluation report to disk."""
        from mlquality.reporting.model_report import save_model_report

        return save_model_report(
            self,
            output_path,
            format=format,
            include_plots=include_plots,
        )

    def generate_report(
        self,
        output_path: str | Path | None = None,
        *,
        format: Literal["html", "json", "markdown", "pdf"] = "html",
        include_plots: bool = True,
    ) -> str | Path:
        """Generate a formatted evaluation report or save it to ``output_path``."""
        if output_path is not None:
            return self.save_report(
                output_path,
                format=format,
                include_plots=include_plots,
            )
        from mlquality.reporting.model_report import render_model_report

        return render_model_report(
            self,
            format=format,
            include_plots=include_plots,
        )

    def summary(self) -> str:
        """Format the full evaluation summary as readable text."""
        sections = [
            f"========== MODEL EVALUATION REPORT ({self.model_name}) ==========",
            f"Task: {self.task} | Test samples: {self.n_samples:,}",
            "",
            self.metrics().summary(),
        ]
        if self.confusion_matrix_result is not None:
            sections.extend(["", self.confusion_matrix_result.summary()])
        if self.roc_auc_result is not None:
            sections.extend(["", self.roc_auc_result.summary()])
        if self.train_test_result is not None:
            sections.extend(["", self.train_test_result.summary()])
        if self.overfitting_result is not None:
            sections.extend(["", self.overfitting_result.summary()])
        sections.append("=" * (48 + len(self.model_name)))
        return "\n".join(sections)


class ModelEvaluator:
    """High-level evaluator for fitted classification and regression models."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()

    def evaluate(
        self,
        model: Any,
        X_test: Any,
        y_test: Any,
        *,
        X_train: Any | None = None,
        y_train: Any | None = None,
        task: Literal["classification", "regression"] | None = None,
        model_name: str | None = None,
    ) -> EvaluationResult:
        """Evaluate a trained ``model`` on holdout test data ``(X_test, y_test)``."""
        if model is None or not hasattr(model, "predict"):
            raise ModelEvaluationError(
                "'model' must be a fitted estimator exposing a 'predict' method."
            )

        X_te, y_te = validate_features_and_target(X_test, y_test)
        assert y_te is not None
        cfg = self.config
        resolved_task = infer_task_type(
            y_te,
            model=model,
            task=task if task is not None else cfg.task,
        )
        resolved_name = model_name or type(model).__name__

        try:
            y_pred = np.asarray(model.predict(X_te))
        except Exception as exc:
            raise ModelEvaluationError(
                f"Failed to generate predictions from '{resolved_name}': {exc}"
            ) from exc

        train_test_res: TrainTestComparisonResult | None = None
        overfitting_res: OverfittingDiagnosisResult | None = None
        if X_train is not None and y_train is not None:
            train_test_res = compare_train_test(
                model,
                X_train,
                y_train,
                X_te,
                y_te,
                task=resolved_task,
            )
            overfitting_res = diagnose_overfitting(train_test=train_test_res)

        y_true_arr = np.asarray(y_te)

        if resolved_task == "classification":
            y_proba, y_score, score_src = extract_model_scores(model, X_te)
            cls_res, roc_res = evaluate_classification(
                y_true_arr,
                y_pred,
                y_proba=y_proba,
                y_score=y_score,
                labels=cfg.labels,
                average=cfg.average,
                pos_label=cfg.pos_label,
                model=model,
                score_source=score_src,
            )

            cm_res = compute_confusion_matrix(
                y_true_arr,
                y_pred,
                labels=cls_res.labels,
                normalize=cfg.confusion_matrix_normalize,
                model=model,
            )

            threshold_res: ThresholdAnalysisResult | None = None
            if cls_res.is_binary and len(cls_res.labels) == 2 and y_proba is not None:
                try:
                    threshold_res = analyze_thresholds(
                        y_true_arr,
                        y_proba,
                        thresholds=cfg.thresholds,
                        labels=cls_res.labels,
                        pos_label=cfg.pos_label,
                        model=model,
                    )
                except Exception:
                    threshold_res = None

            return EvaluationResult(
                task=resolved_task,
                model_name=resolved_name,
                n_samples=len(y_true_arr),
                classification_result=cls_res,
                confusion_matrix_result=cm_res,
                roc_auc_result=roc_res,
                threshold_result=threshold_res,
                train_test_result=train_test_res,
                overfitting_result=overfitting_res,
                y_true=y_true_arr,
                y_pred=y_pred,
            )

        reg_res = evaluate_regression(y_true_arr, y_pred)
        return EvaluationResult(
            task=resolved_task,
            model_name=resolved_name,
            n_samples=len(y_true_arr),
            regression_result=reg_res,
            train_test_result=train_test_res,
            overfitting_result=overfitting_res,
            y_true=y_true_arr,
            y_pred=y_pred,
        )


__all__ = [
    "ClassificationMetricsResult",
    "ComparisonResult",
    "ConfusionMatrixResult",
    "CrossValidationResult",
    "EvaluationConfig",
    "EvaluationResult",
    "ModelComparison",
    "ModelEvaluator",
    "OverfittingDiagnosisResult",
    "RegressionMetricsResult",
    "RocAucResult",
    "ThresholdAnalysisResult",
    "TrainTestComparisonResult",
    "analyze_thresholds",
    "compare_train_test",
    "compute_confusion_matrix",
    "compute_roc_auc",
    "diagnose_overfitting",
    "evaluate_classification",
    "evaluate_regression",
    "run_cross_validation",
]
