"""ROC curve and ROC-AUC analysis for binary and multiclass classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

from mlquality.evaluation.confusion_matrix import resolve_class_labels
from mlquality.utils.exceptions import ConfigurationError, DataValidationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import to_serializable


def extract_model_scores(
    model: Any, X: Any
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Extract probability estimates and/or decision scores from a classifier.

    Returns ``(y_proba, y_score, score_source)``.
    """
    y_proba: np.ndarray | None = None
    y_score: np.ndarray | None = None
    source: str | None = None

    if hasattr(model, "predict_proba"):
        try:
            y_proba = np.asarray(model.predict_proba(X))
            y_score = y_proba
            source = "predict_proba"
        except Exception:
            y_proba = None

    if y_score is None and hasattr(model, "decision_function"):
        try:
            y_score = np.asarray(model.decision_function(X))
            source = "decision_function"
        except Exception:
            y_score = None

    return y_proba, y_score, source


@dataclass
class RocCurveData:
    """Curve coordinates and AUC for a single class or binary problem."""

    label: str
    fpr: list[float]
    tpr: list[float]
    thresholds: list[float]
    auc: float

    def to_dict(self) -> dict[str, Any]:
        """Convert curve data into a dictionary."""
        return {
            "label": self.label,
            "auc": self.auc,
            "fpr": self.fpr,
            "tpr": self.tpr,
            "thresholds": self.thresholds,
        }


@dataclass
class RocAucResult(BaseResult):
    """Structured ROC-AUC analysis result."""

    available: bool
    is_binary: bool
    roc_auc: float | None
    macro_roc_auc: float | None = None
    weighted_roc_auc: float | None = None
    per_class_auc: dict[str, float] = field(default_factory=dict)
    curves: list[RocCurveData] = field(default_factory=list)
    score_source: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert ROC-AUC result into a serializable dictionary."""
        return to_serializable(
            {
                "available": self.available,
                "is_binary": self.is_binary,
                "roc_auc": round(self.roc_auc, 6) if self.roc_auc is not None else None,
                "macro_roc_auc": (
                    round(self.macro_roc_auc, 6)
                    if self.macro_roc_auc is not None
                    else None
                ),
                "weighted_roc_auc": (
                    round(self.weighted_roc_auc, 6)
                    if self.weighted_roc_auc is not None
                    else None
                ),
                "per_class_auc": {
                    k: round(v, 6) for k, v in self.per_class_auc.items()
                },
                "score_source": self.score_source,
                "reason": self.reason,
                "curves": [curve.to_dict() for curve in self.curves],
            }
        )

    def summary(self) -> str:
        """Format ROC-AUC metrics into a concise human-readable summary."""
        lines = ["ROC-AUC Analysis", "----------------"]
        if not self.available:
            lines.append(f"Unavailable: {self.reason or 'scores not provided'}")
            return "\n".join(lines)

        if self.is_binary:
            val = f"{self.roc_auc:.4f}" if self.roc_auc is not None else "N/A"
            lines.append(f"ROC-AUC: {val}")
        else:
            macro_str = (
                f"{self.macro_roc_auc:.4f}" if self.macro_roc_auc is not None else "N/A"
            )
            weighted_str = (
                f"{self.weighted_roc_auc:.4f}"
                if self.weighted_roc_auc is not None
                else "N/A"
            )
            lines.append(f"Macro ROC-AUC (OvR):    {macro_str}")
            lines.append(f"Weighted ROC-AUC (OvR): {weighted_str}")
            for cls_name, cls_auc in self.per_class_auc.items():
                lines.append(f"  Class {cls_name}: {cls_auc:.4f}")
        return "\n".join(lines)


def compute_roc_auc(
    y_true: Any,
    y_score: Any | None,
    *,
    labels: Sequence[Any] | None = None,
    pos_label: Any | None = None,
    multi_class: Literal["ovr", "ovo"] = "ovr",
    score_source: str | None = None,
) -> RocAucResult:
    """Compute binary or multiclass ROC-AUC and ROC curves cleanly."""
    if multi_class not in ("ovr", "ovo"):
        raise ConfigurationError("'multi_class' must be 'ovr' or 'ovo'.")

    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim != 1 or len(y_true_arr) == 0:
        raise DataValidationError("'y_true' must be a non-empty 1-dimensional array.")
    if bool(pd.Series(y_true_arr).isna().any()):
        raise DataValidationError("'y_true' must not contain missing values.")

    resolved_labels = resolve_class_labels(y_true_arr, labels=labels)
    n_classes = len(resolved_labels)

    if y_score is None:
        return RocAucResult(
            available=False,
            is_binary=n_classes <= 2,
            roc_auc=None,
            score_source=score_source,
            reason="Model does not provide predict_proba or decision_function scores.",
        )

    if len(pd.Series(y_true_arr).dropna().unique()) < 2:
        return RocAucResult(
            available=False,
            is_binary=n_classes <= 2,
            roc_auc=None,
            score_source=score_source,
            reason="ROC-AUC requires at least 2 distinct classes present in y_true.",
        )

    scores = np.asarray(y_score, dtype=float)
    if len(scores) != len(y_true_arr):
        raise DataValidationError(
            f"Mismatched lengths: y_true has {len(y_true_arr)} samples, "
            f"but y_score has {len(scores)}."
        )
    if bool(np.any(np.isnan(scores))):
        return RocAucResult(
            available=False,
            is_binary=n_classes <= 2,
            roc_auc=None,
            score_source=score_source,
            reason="Model scores contain NaN values.",
        )

    if n_classes == 2:
        positive = resolved_labels[1] if pos_label is None else pos_label
        if positive not in resolved_labels:
            raise ConfigurationError(
                f"pos_label={positive!r} is not in class labels {resolved_labels}."
            )
        if scores.ndim == 2:
            if scores.shape[1] == 2:
                pos_idx = resolved_labels.index(positive)
                pos_scores = scores[:, pos_idx]
            elif scores.shape[1] == 1:
                pos_scores = scores[:, 0]
            else:
                return RocAucResult(
                    available=False,
                    is_binary=True,
                    roc_auc=None,
                    score_source=score_source,
                    reason=f"Unexpected score shape {scores.shape} for binary ROC-AUC.",
                )
        elif scores.ndim == 1:
            pos_scores = scores
        else:
            return RocAucResult(
                available=False,
                is_binary=True,
                roc_auc=None,
                score_source=score_source,
                reason=f"Unsupported score dimensions: {scores.ndim}D.",
            )

        y_bin = np.asarray(y_true_arr == positive, dtype=int)
        fpr, tpr, thresholds = roc_curve(y_bin, pos_scores)
        auc_val = float(roc_auc_score(y_bin, pos_scores))
        curve = RocCurveData(
            label=str(positive),
            fpr=[round(float(x), 6) for x in fpr],
            tpr=[round(float(x), 6) for x in tpr],
            thresholds=[
                round(float(x), 6) if np.isfinite(x) else float(x) for x in thresholds
            ],
            auc=round(auc_val, 6),
        )
        return RocAucResult(
            available=True,
            is_binary=True,
            roc_auc=auc_val,
            macro_roc_auc=auc_val,
            weighted_roc_auc=auc_val,
            per_class_auc={str(positive): auc_val},
            curves=[curve],
            score_source=score_source,
        )

    # Multiclass ROC-AUC
    if scores.ndim != 2 or scores.shape[1] != n_classes:
        return RocAucResult(
            available=False,
            is_binary=False,
            roc_auc=None,
            score_source=score_source,
            reason=(
                f"Multiclass ROC-AUC requires 2D scores of shape (n_samples, {n_classes}); "
                f"got {scores.shape}."
            ),
        )

    # Ensure scores represent probabilities if coming from decision_function
    row_sums = scores.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3) or np.any(scores < 0):
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    else:
        probs = scores

    try:
        macro_auc = float(
            roc_auc_score(
                y_true_arr,
                probs,
                labels=resolved_labels,
                multi_class=multi_class,
                average="macro",
            )
        )
        weighted_auc = float(
            roc_auc_score(
                y_true_arr,
                probs,
                labels=resolved_labels,
                multi_class=multi_class,
                average="weighted",
            )
        )
    except ValueError as exc:
        return RocAucResult(
            available=False,
            is_binary=False,
            roc_auc=None,
            score_source=score_source,
            reason=str(exc),
        )

    y_bin_mat = np.asarray(label_binarize(y_true_arr, classes=resolved_labels))
    curves: list[RocCurveData] = []
    per_class_auc: dict[str, float] = {}
    for idx, label in enumerate(resolved_labels):
        if y_bin_mat[:, idx].sum() == 0 or y_bin_mat[:, idx].sum() == len(y_true_arr):
            continue
        fpr, tpr, thresholds = roc_curve(y_bin_mat[:, idx], probs[:, idx])
        cls_auc = float(sklearn_auc(fpr, tpr))
        per_class_auc[str(label)] = cls_auc
        curves.append(
            RocCurveData(
                label=str(label),
                fpr=[round(float(x), 6) for x in fpr],
                tpr=[round(float(x), 6) for x in tpr],
                thresholds=[
                    round(float(x), 6) if np.isfinite(x) else float(x)
                    for x in thresholds
                ],
                auc=round(cls_auc, 6),
            )
        )

    return RocAucResult(
        available=True,
        is_binary=False,
        roc_auc=macro_auc,
        macro_roc_auc=macro_auc,
        weighted_roc_auc=weighted_auc,
        per_class_auc=per_class_auc,
        curves=curves,
        score_source=score_source,
    )
