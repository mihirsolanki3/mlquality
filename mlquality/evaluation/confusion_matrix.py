"""Confusion matrix computation and labeled representation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

from mlquality.utils.exceptions import ConfigurationError, DataValidationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import to_serializable


def _sort_labels(values: Sequence[Any]) -> list[Any]:
    """Sort class labels naturally when comparable, falling back to string order."""
    unique_vals = list(values)
    try:
        return sorted(unique_vals)
    except TypeError:
        return sorted(unique_vals, key=lambda x: (type(x).__name__, str(x)))


def resolve_class_labels(
    y_true: Any,
    y_pred: Any | None = None,
    *,
    labels: Sequence[Any] | None = None,
    model: Any | None = None,
) -> list[Any]:
    """Resolve deterministic class label ordering."""
    if labels is not None:
        resolved = list(labels)
        if not resolved:
            raise ConfigurationError("'labels' cannot be empty when specified.")
        return resolved

    y_true_arr = np.asarray(y_true)
    if y_true_arr.size == 0:
        raise DataValidationError("'y_true' cannot be empty when resolving class labels.")

    y_pred_arr = np.asarray(y_pred) if y_pred is not None else None

    if model is not None and hasattr(model, "classes_"):
        model_classes = list(model.classes_)
        observed = set(y_true_arr.tolist())
        if y_pred_arr is not None:
            observed.update(y_pred_arr.tolist())
        if observed and observed.issubset(set(model_classes)):
            return model_classes

    if y_pred_arr is not None:
        try:
            combined = np.concatenate([y_true_arr, y_pred_arr])
        except (TypeError, ValueError):
            combined = np.array(
                list(y_true_arr.tolist()) + list(y_pred_arr.tolist()),
                dtype=object,
            )
    else:
        combined = y_true_arr

    unique_vals = list(pd.Series(combined).dropna().unique())
    resolved = _sort_labels(unique_vals)
    if not resolved:
        raise DataValidationError("No non-missing class labels found.")
    return resolved


@dataclass
class ConfusionMatrixResult(BaseResult):
    """Structured confusion matrix result with explicit class labels."""

    matrix: np.ndarray
    labels: list[Any]
    normalize: Literal["true", "pred", "all"] | None
    total_samples: int
    per_class_stats: list[dict[str, Any]]

    def to_dataframe(self) -> pd.DataFrame:
        """Return the confusion matrix as a labeled pandas DataFrame."""
        idx = pd.Index([f"true_{lbl}" for lbl in self.labels])
        cols = pd.Index([f"pred_{lbl}" for lbl in self.labels])
        return pd.DataFrame(self.matrix, index=idx, columns=cols)

    def to_dict(self) -> dict[str, Any]:
        """Convert confusion matrix result to a serializable dictionary."""
        return to_serializable(
            {
                "labels": self.labels,
                "normalize": self.normalize,
                "total_samples": self.total_samples,
                "matrix": self.matrix.tolist(),
                "per_class_stats": self.per_class_stats,
            }
        )

    def summary(self) -> str:
        """Format the labeled confusion matrix as a readable table."""
        df = self.to_dataframe()
        header = f"Confusion Matrix (normalize={self.normalize or 'none'})"
        return f"{header}\n{'-' * len(header)}\n{df.to_string()}"


def compute_confusion_matrix(
    y_true: Any,
    y_pred: Any,
    *,
    labels: Sequence[Any] | None = None,
    normalize: Literal["true", "pred", "all"] | None = None,
    model: Any | None = None,
) -> ConfusionMatrixResult:
    """Compute a labeled confusion matrix and per-class TP/FP/FN/TN counts."""
    if normalize not in (None, "true", "pred", "all"):
        raise ConfigurationError(
            "'normalize' must be None, 'true', 'pred', or 'all'."
        )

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

    resolved_labels = resolve_class_labels(
        y_true_arr, y_pred_arr, labels=labels, model=model
    )

    raw_cm = sklearn_confusion_matrix(
        y_true_arr, y_pred_arr, labels=resolved_labels
    )
    total = int(raw_cm.sum())
    per_class: list[dict[str, Any]] = []
    for idx, label in enumerate(resolved_labels):
        tp = int(raw_cm[idx, idx])
        fp = int(raw_cm[:, idx].sum() - tp)
        fn = int(raw_cm[idx, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        per_class.append(
            {
                "label": to_serializable(label),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    display_cm = (
        sklearn_confusion_matrix(
            y_true_arr, y_pred_arr, labels=resolved_labels, normalize=normalize
        )
        if normalize is not None
        else raw_cm
    )

    return ConfusionMatrixResult(
        matrix=display_cm,
        labels=resolved_labels,
        normalize=normalize,
        total_samples=total,
        per_class_stats=per_class,
    )
