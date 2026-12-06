"""Model evaluation visualization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlquality.evaluation.classification import ThresholdAnalysisResult
from mlquality.evaluation.comparison import ComparisonResult
from mlquality.evaluation.confusion_matrix import ConfusionMatrixResult
from mlquality.evaluation.roc_auc import RocAucResult
from mlquality.utils.exceptions import ModelEvaluationError
from mlquality.visualization._helpers import import_pyplot


def plot_confusion_matrix(
    cm_result: ConfusionMatrixResult,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot a labeled confusion matrix heatmap."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
    else:
        fig = ax.figure

    mat = cm_result.matrix
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = [str(lbl) for lbl in cm_result.labels]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")

    thresh = float(mat.max()) / 2.0 if mat.size else 0.0
    is_float = np.issubdtype(mat.dtype, np.floating)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text = f"{val:.2f}" if is_float else f"{int(val)}"
            color = "white" if val > thresh else "black"
            ax.text(j, i, text, ha="center", va="center", color=color)

    fig.tight_layout()
    return fig


def plot_roc_curve(
    roc_result: RocAucResult,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot binary or multiclass One-vs-Rest ROC curves."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    else:
        fig = ax.figure

    if not roc_result.available or not roc_result.curves:
        ax.text(
            0.5,
            0.5,
            roc_result.reason or "ROC curve unavailable",
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        return fig

    for curve in roc_result.curves:
        ax.plot(curve.fpr, curve.tpr, lw=2, label=f"{curve.label} (AUC = {curve.auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_threshold_curve(
    threshold_result: ThresholdAnalysisResult,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot precision, recall, and F1 across decision thresholds."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4))
    else:
        fig = ax.figure

    df = threshold_result.to_dataframe()
    for col, color in [("precision", "#2563eb"), ("recall", "#16a34a"), ("f1", "#dc2626")]:
        ax.plot(df["threshold"], df[col], marker="o", label=col.title(), color=color)

    ax.axvline(
        threshold_result.best_f1_threshold,
        linestyle="--",
        color="#64748b",
        label=f"Best F1 ({threshold_result.best_f1_threshold:.2f})",
    )
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Classification Threshold Tradeoff")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_model_comparison(
    comparison_result: ComparisonResult,
    *,
    metric: str | None = None,
    ax: Any | None = None,
) -> Any:
    """Plot a horizontal bar chart comparing models on the selected metric."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    df = comparison_result.table
    target_metric = metric or comparison_result.scoring
    if target_metric not in df.columns:
        raise ModelEvaluationError(
            f"Metric '{target_metric}' not found in comparison table columns: {list(df.columns)}."
        )

    ordered = df.iloc[::-1]
    ax.barh(ordered["Model"], ordered[target_metric], color="#2563eb")
    ax.set_xlabel(target_metric.upper())
    ax.set_title(f"Model Comparison ({target_metric})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_residuals(
    eval_result: Any,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot predicted values vs residuals for regression evaluation results."""
    plt = import_pyplot()
    if getattr(eval_result, "regression_result", None) is None or eval_result.y_pred is None:
        raise ModelEvaluationError(
            "Residual plots require a regression EvaluationResult with predictions."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4))
    else:
        fig = ax.figure

    residuals = eval_result.regression_result.residuals
    y_pred = np.asarray(eval_result.y_pred, dtype=float)
    ax.scatter(y_pred, residuals, alpha=0.65, color="#2563eb", edgecolors="white", linewidth=0.5)
    ax.axhline(0.0, linestyle="--", color="#dc2626", lw=1.2)
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals (y_true - y_pred)")
    ax.set_title("Residual Plot")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
