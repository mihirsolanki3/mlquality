"""Dataset quality visualization utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from mlquality.data.outliers import OutlierResult
from mlquality.data.profiler import CorrelationResult, TargetAnalysisResult
from mlquality.data.missing_values import MissingValueResult
from mlquality.visualization._helpers import import_pyplot


def plot_missing_values(
    missing_result: MissingValueResult,
    *,
    top_n: int = 15,
    ax: Any | None = None,
) -> Any:
    """Plot a horizontal bar chart of missing value percentages by column."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.2))
    else:
        fig = ax.figure

    affected = missing_result.missing_columns()[:top_n]
    if not affected:
        ax.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        ax.set_axis_off()
        return fig

    cols = [item.column for item in reversed(affected)]
    pcts = [item.missing_percentage for item in reversed(affected)]
    colors = [
        "#dc2626" if item.severity == "critical" else "#f59e0b" if item.severity == "warning" else "#3b82f6"
        for item in reversed(affected)
    ]

    ax.barh(cols, pcts, color=colors)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missing Values by Column")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_outliers(
    data: pd.DataFrame,
    outlier_result: OutlierResult,
    *,
    columns: Sequence[str] | None = None,
    max_cols: int = 4,
) -> Any:
    """Plot boxplots for numeric columns with detected potential outliers."""
    plt = import_pyplot()
    if columns is not None:
        target_cols = [c for c in columns if c in data.columns][:max_cols]
    else:
        affected = [c.column for c in outlier_result.columns_with_outliers()]
        if not affected:
            affected = [c.column for c in outlier_result.column_details]
        target_cols = affected[:max_cols]

    if not target_cols:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No numeric columns available", ha="center", va="center")
        ax.set_axis_off()
        return fig

    fig, axes = plt.subplots(1, len(target_cols), figsize=(3.6 * len(target_cols), 4))
    if len(target_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, target_cols):
        vals = data[col].dropna().astype(float)
        ax.boxplot(vals, patch_artist=True, boxprops={"facecolor": "#93c5fd"})
        ax.set_title(col)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(f"Outlier Distribution ({outlier_result.method})", y=1.02)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    correlation_result: CorrelationResult,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot a correlation matrix heatmap for numeric features."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
    else:
        fig = ax.figure

    corr = correlation_result.correlation_matrix
    if corr.empty:
        ax.text(0.5, 0.5, "Insufficient numeric features for correlation", ha="center", va="center")
        ax.set_axis_off()
        return fig

    # Cap display to first 15 columns for readability
    if corr.shape[0] > 15:
        corr = corr.iloc[:15, :15]

    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = list(corr.columns)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(f"Feature Correlation ({correlation_result.method.title()})")
    fig.tight_layout()
    return fig


def plot_target_distribution(
    target_result: TargetAnalysisResult,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot class counts for classification targets or distribution summary."""
    plt = import_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4))
    else:
        fig = ax.figure

    if target_result.task_type == "classification" and target_result.class_counts:
        labels = list(target_result.class_counts.keys())
        counts = list(target_result.class_counts.values())
        ax.bar(labels, counts, color="#2563eb")
        ax.set_ylabel("Count")
        ax.set_xlabel("Class")
        ax.set_title(f"Target Distribution: {target_result.target_column}")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax.text(
            0.5,
            0.5,
            f"Target: {target_result.target_column}\nTask: {target_result.task_type}",
            ha="center",
            va="center",
        )
        ax.set_axis_off()

    fig.tight_layout()
    return fig
