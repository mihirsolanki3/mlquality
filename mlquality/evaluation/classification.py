"""Classification metrics, class-wise reports, and threshold analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from mlquality.evaluation.confusion_matrix import resolve_class_labels
from mlquality.evaluation.roc_auc import RocAucResult, compute_roc_auc
from mlquality.utils.exceptions import (
    ConfigurationError,
    DataValidationError,
    ModelEvaluationError,
)
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import to_serializable


def _validate_classification_arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D aligned non-empty classification target and prediction arrays."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1:
        raise DataValidationError(
            "'y_true' and 'y_pred' must be 1-dimensional arrays."
        )
    if len(y_true_arr) == 0:
        raise DataValidationError("'y_true' and 'y_pred' cannot be empty.")
    if len(y_true_arr) != len(y_pred_arr):
        raise DataValidationError(
            f"Mismatched lengths: y_true has {len(y_true_arr)} samples, "
            f"but y_pred has {len(y_pred_arr)}."
        )
    if bool(pd.Series(y_true_arr).isna().any()) or bool(pd.Series(y_pred_arr).isna().any()):
        raise DataValidationError(
            "'y_true' and 'y_pred' must not contain missing (NaN/None) values."
        )
    return y_true_arr, y_pred_arr


@dataclass
class ClassificationMetricsResult(BaseResult):
    """Structured classification performance metrics and class-wise report."""

    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    average: str
    labels: list[Any]
    is_binary: bool
    roc_auc: float | None = None
    log_loss: float | None = None
    per_class_report: dict[str, dict[str, float | int]] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Return class-wise precision, recall, F1, and support as a DataFrame."""
        if not self.per_class_report:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for label, stats in self.per_class_report.items():
            row: dict[str, Any] = {"label": label}
            row.update(stats)
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """Convert classification metrics into a serializable dictionary."""
        return to_serializable(
            {
                "accuracy": round(self.accuracy, 6),
                "balanced_accuracy": round(self.balanced_accuracy, 6),
                "precision": round(self.precision, 6),
                "recall": round(self.recall, 6),
                "f1": round(self.f1, 6),
                "average": self.average,
                "is_binary": self.is_binary,
                "labels": self.labels,
                "roc_auc": round(self.roc_auc, 6) if self.roc_auc is not None else None,
                "log_loss": round(self.log_loss, 6) if self.log_loss is not None else None,
                "per_class_report": self.per_class_report,
            }
        )

    def summary(self) -> str:
        """Format classification metrics into a readable summary."""
        lines = [
            f"Classification Metrics (average={self.average})",
            "----------------------",
            f"Accuracy:          {self.accuracy:.4f}",
            f"Balanced Accuracy: {self.balanced_accuracy:.4f}",
            f"Precision:         {self.precision:.4f}",
            f"Recall:            {self.recall:.4f}",
            f"F1-Score:          {self.f1:.4f}",
        ]
        if self.roc_auc is not None:
            lines.append(f"ROC-AUC:           {self.roc_auc:.4f}")
        if self.log_loss is not None:
            lines.append(f"Log Loss:          {self.log_loss:.4f}")
        return "\n".join(lines)


@dataclass
class ThresholdAnalysisResult(BaseResult):
    """Structured precision/recall/F1 metrics across decision thresholds."""

    pos_label: Any
    thresholds: list[float]
    records: list[dict[str, float]]
    best_f1_threshold: float

    def to_dataframe(self) -> pd.DataFrame:
        """Return threshold sweep metrics as a DataFrame."""
        return pd.DataFrame(self.records)

    def to_dict(self) -> dict[str, Any]:
        """Convert threshold analysis into a serializable dictionary."""
        return to_serializable(
            {
                "pos_label": self.pos_label,
                "best_f1_threshold": self.best_f1_threshold,
                "records": self.records,
            }
        )

    def summary(self) -> str:
        """Format threshold comparison table."""
        df = self.to_dataframe()
        header = (
            f"Threshold Analysis (pos_label={self.pos_label}, "
            f"best_f1_threshold={self.best_f1_threshold:.2f})"
        )
        return f"{header}\n{'-' * len(header)}\n{df.to_string(index=False)}"


def evaluate_classification(
    y_true: Any,
    y_pred: Any,
    *,
    y_proba: Any | None = None,
    y_score: Any | None = None,
    labels: Sequence[Any] | None = None,
    average: Literal["binary", "micro", "macro", "weighted"] | None = None,
    pos_label: Any | None = None,
    model: Any | None = None,
    score_source: str | None = None,
) -> tuple[ClassificationMetricsResult, RocAucResult]:
    """Compute core classification metrics, per-class report, and ROC-AUC."""
    y_true_arr, y_pred_arr = _validate_classification_arrays(y_true, y_pred)
    resolved_labels = resolve_class_labels(
        y_true_arr, y_pred_arr, labels=labels, model=model
    )
    is_binary = len(resolved_labels) <= 2

    if average is None:
        resolved_avg: Literal["binary", "micro", "macro", "weighted"] = (
            "binary" if is_binary else "weighted"
        )
    else:
        if average not in ("binary", "micro", "macro", "weighted"):
            raise ConfigurationError(
                f"Unsupported average='{average}'. "
                "Choose 'binary', 'micro', 'macro', or 'weighted'."
            )
        if average == "binary" and not is_binary:
            raise ConfigurationError(
                "average='binary' cannot be used with multiclass targets; "
                "use 'weighted', 'macro', or 'micro'."
            )
        resolved_avg = average

    resolved_pos = (
        pos_label
        if pos_label is not None
        else (resolved_labels[1] if len(resolved_labels) == 2 else resolved_labels[0])
    )
    if resolved_avg == "binary" and resolved_pos not in resolved_labels:
        raise ConfigurationError(
            f"pos_label={resolved_pos!r} is not in class labels {resolved_labels}."
        )

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    if resolved_avg == "binary":
        prec = float(
            np.asarray(
                precision_score(
                    y_true_arr,
                    y_pred_arr,
                    average="binary",
                    pos_label=resolved_pos,
                    zero_division=0,
                )
            ).item()
        )
        rec = float(
            np.asarray(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    average="binary",
                    pos_label=resolved_pos,
                    zero_division=0,
                )
            ).item()
        )
        f1 = float(
            np.asarray(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    average="binary",
                    pos_label=resolved_pos,
                    zero_division=0,
                )
            ).item()
        )
    else:
        prec = float(
            np.asarray(
                precision_score(
                    y_true_arr,
                    y_pred_arr,
                    average=resolved_avg,
                    labels=resolved_labels,
                    zero_division=0,
                )
            ).item()
        )
        rec = float(
            np.asarray(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    average=resolved_avg,
                    labels=resolved_labels,
                    zero_division=0,
                )
            ).item()
        )
        f1 = float(
            np.asarray(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    average=resolved_avg,
                    labels=resolved_labels,
                    zero_division=0,
                )
            ).item()
        )

    raw_report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=resolved_labels,
        output_dict=True,
        zero_division=0,
    )
    per_class: dict[str, dict[str, float | int]] = {}
    if isinstance(raw_report, dict):
        for key, val in raw_report.items():
            if isinstance(val, dict):
                per_class[str(key)] = {
                    "precision": round(float(val["precision"]), 6),
                    "recall": round(float(val["recall"]), 6),
                    "f1-score": round(float(val["f1-score"]), 6),
                    "support": int(val["support"]),
                }

    score_input = y_proba if y_proba is not None else y_score
    roc_res = compute_roc_auc(
        y_true_arr,
        score_input,
        labels=resolved_labels,
        pos_label=resolved_pos,
        score_source=score_source,
    )

    ll_val: float | None = None
    if y_proba is not None and len(pd.Series(y_true_arr).dropna().unique()) >= 2:
        try:
            ll_val = float(log_loss(y_true_arr, y_proba, labels=resolved_labels))
        except (ValueError, TypeError):
            ll_val = None

    metrics_res = ClassificationMetricsResult(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        f1=f1,
        average=resolved_avg,
        labels=resolved_labels,
        is_binary=is_binary,
        roc_auc=roc_res.roc_auc,
        log_loss=ll_val,
        per_class_report=per_class,
    )
    return metrics_res, roc_res


def analyze_thresholds(
    y_true: Any,
    y_proba: Any,
    *,
    thresholds: Sequence[float] | None = None,
    labels: Sequence[Any] | None = None,
    pos_label: Any | None = None,
    model: Any | None = None,
) -> ThresholdAnalysisResult:
    """Evaluate precision, recall, F1, and accuracy across probability thresholds."""
    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim != 1 or len(y_true_arr) == 0:
        raise DataValidationError("'y_true' must be a non-empty 1-dimensional array.")
    if bool(pd.Series(y_true_arr).isna().any()):
        raise DataValidationError("'y_true' must not contain missing values.")

    resolved_labels = resolve_class_labels(y_true_arr, labels=labels, model=model)
    if len(resolved_labels) != 2:
        raise ModelEvaluationError(
            "Threshold analysis is supported only for binary classification tasks."
        )

    positive = resolved_labels[1] if pos_label is None else pos_label
    if positive not in resolved_labels:
        raise ConfigurationError(
            f"pos_label={positive!r} is not in class labels {resolved_labels}."
        )
    negative = resolved_labels[0] if resolved_labels[1] == positive else resolved_labels[1]

    proba_arr = np.asarray(y_proba, dtype=float)
    if len(proba_arr) != len(y_true_arr):
        raise DataValidationError(
            f"Mismatched lengths: y_true has {len(y_true_arr)} samples, "
            f"but y_proba has {len(proba_arr)}."
        )
    if not bool(np.all(np.isfinite(proba_arr))):
        raise DataValidationError(
            "'y_proba' must contain only finite values (no NaN or Inf)."
        )

    if proba_arr.ndim == 2:
        if proba_arr.shape[1] != 2:
            raise ModelEvaluationError(
                "Expected 2 probability columns for binary threshold analysis, "
                f"got {proba_arr.shape[1]}."
            )
        if model is not None and hasattr(model, "classes_"):
            model_classes = list(model.classes_)
            if len(model_classes) == 2 and positive in model_classes:
                pos_col = model_classes.index(positive)
            else:
                pos_col = resolved_labels.index(positive)
        else:
            pos_col = resolved_labels.index(positive)
        pos_scores = proba_arr[:, pos_col]
    elif proba_arr.ndim == 1:
        pos_scores = proba_arr
    else:
        raise ModelEvaluationError("y_proba must be 1D or 2D for threshold analysis.")

    thresh_list = (
        [float(t) for t in thresholds]
        if thresholds is not None
        else [round(0.1 * i, 2) for i in range(1, 10)]
    )
    if not thresh_list:
        raise ConfigurationError("'thresholds' cannot be empty.")
    if any(not (0.0 <= t <= 1.0) for t in thresh_list):
        raise ConfigurationError("All thresholds must lie in [0.0, 1.0].")

    y_bin = np.asarray(y_true_arr == positive, dtype=int)
    records: list[dict[str, float]] = []
    best_f1 = -1.0
    best_thresh = thresh_list[0]

    for thr in thresh_list:
        y_hat = np.where(pos_scores >= thr, positive, negative)
        y_hat_bin = np.asarray(y_hat == positive, dtype=int)
        acc = float(accuracy_score(y_bin, y_hat_bin))
        prec = float(np.asarray(precision_score(y_bin, y_hat_bin, zero_division=0)).item())
        rec = float(np.asarray(recall_score(y_bin, y_hat_bin, zero_division=0)).item())
        f1 = float(np.asarray(f1_score(y_bin, y_hat_bin, zero_division=0)).item())
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thr
        records.append(
            {
                "threshold": round(thr, 4),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "predicted_positive_rate": round(float(y_hat_bin.mean()), 4),
            }
        )

    return ThresholdAnalysisResult(
        pos_label=positive,
        thresholds=thresh_list,
        records=records,
        best_f1_threshold=best_thresh,
    )
