"""Dataset profiling, correlation analysis, and target variable diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    ensure_dataframe,
    infer_task_type,
    to_serializable,
    validate_column_exists,
)


@dataclass(frozen=True)
class ColumnProfile:
    """Summary statistics for a single dataset column."""

    column: str
    dtype: str
    kind: str
    count: int
    missing: int
    unique: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    skewness: float | None = None
    top_value: Any | None = None
    top_freq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert column profile to a dictionary."""
        return {
            "column": self.column,
            "dtype": self.dtype,
            "kind": self.kind,
            "count": self.count,
            "missing": self.missing,
            "unique": self.unique,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "q25": self.q25,
            "median": self.median,
            "q75": self.q75,
            "max": self.max,
            "skewness": self.skewness,
            "top_value": self.top_value,
            "top_freq": self.top_freq,
        }


@dataclass(frozen=True)
class CorrelationPair:
    """A pair of numeric features whose correlation exceeds the configured threshold."""

    feature_1: str
    feature_2: str
    correlation: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        """Convert correlation pair into a dictionary."""
        return {
            "feature_1": self.feature_1,
            "feature_2": self.feature_2,
            "correlation": self.correlation,
            "method": self.method,
        }


@dataclass
class CorrelationResult(BaseResult):
    """Structured result from numeric feature correlation analysis."""

    method: str
    threshold: float
    numeric_columns: list[str]
    high_correlation_pairs: list[CorrelationPair]
    correlation_matrix: pd.DataFrame

    def to_dataframe(self) -> pd.DataFrame:
        """Return high-correlation pairs as a DataFrame."""
        if not self.high_correlation_pairs:
            return pd.DataFrame(
                columns=["feature_1", "feature_2", "correlation", "method"]
            )
        return pd.DataFrame([pair.to_dict() for pair in self.high_correlation_pairs])

    def to_dict(self) -> dict[str, Any]:
        """Convert correlation result into a serializable dictionary."""
        return to_serializable(
            {
                "method": self.method,
                "threshold": self.threshold,
                "numeric_columns": self.numeric_columns,
                "high_correlation_pairs": [
                    pair.to_dict() for pair in self.high_correlation_pairs
                ],
                "correlation_matrix": (
                    self.correlation_matrix.to_dict()
                    if not self.correlation_matrix.empty
                    else {}
                ),
            }
        )

    def summary(self) -> str:
        """Return a concise correlation summary."""
        lines = [
            f"Correlation Analysis (method={self.method}, |r| >= {self.threshold})",
            "--------------------",
        ]
        if len(self.numeric_columns) < 2:
            lines.append("Fewer than 2 numeric columns available for correlation analysis.")
        elif not self.high_correlation_pairs:
            lines.append(
                f"No feature pairs exceed |r| >= {self.threshold} across "
                f"{len(self.numeric_columns)} numeric columns."
            )
        else:
            for pair in self.high_correlation_pairs:
                lines.append(
                    f"  {pair.feature_1} <-> {pair.feature_2}: {pair.correlation:.4f}"
                )
        return "\n".join(lines)


@dataclass
class TargetAnalysisResult(BaseResult):
    """Structured target variable distribution and imbalance analysis."""

    target_column: str
    task_type: str
    total_count: int
    missing_count: int
    unique_count: int
    class_counts: dict[str, int] = field(default_factory=dict)
    class_percentages: dict[str, float] = field(default_factory=dict)
    imbalance_ratio: float | None = None
    is_imbalanced: bool = False
    numeric_summary: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert target analysis result into a serializable dictionary."""
        return to_serializable(
            {
                "target_column": self.target_column,
                "task_type": self.task_type,
                "total_count": self.total_count,
                "missing_count": self.missing_count,
                "unique_count": self.unique_count,
                "class_counts": self.class_counts,
                "class_percentages": self.class_percentages,
                "imbalance_ratio": self.imbalance_ratio,
                "is_imbalanced": self.is_imbalanced,
                "numeric_summary": self.numeric_summary,
            }
        )

    def summary(self) -> str:
        """Format a concise target variable summary."""
        lines = [
            f"Target Analysis ({self.target_column})",
            "---------------",
            f"Inferred task: {self.task_type} | Missing: {self.missing_count:,} "
            f"| Unique: {self.unique_count:,}",
        ]
        if self.task_type == "classification" and self.class_counts:
            for cls_name, cnt in self.class_counts.items():
                pct = self.class_percentages.get(cls_name, 0.0)
                lines.append(f"  Class {cls_name}: {cnt:,} ({pct:.2f}%)")
            if self.imbalance_ratio is not None:
                flag = " [IMBALANCED]" if self.is_imbalanced else ""
                lines.append(f"  Majority/minority ratio: {self.imbalance_ratio:.2f}x{flag}")
        elif self.numeric_summary:
            mean_val = self.numeric_summary.get("mean")
            std_val = self.numeric_summary.get("std")
            min_val = self.numeric_summary.get("min")
            max_val = self.numeric_summary.get("max")
            lines.append(
                f"  mean={mean_val}, std={std_val}, min={min_val}, max={max_val}"
            )
        return "\n".join(lines)


@dataclass
class DatasetProfileResult(BaseResult):
    """Complete dataset profile including column stats, correlations, and optional target."""

    rows: int
    columns: int
    memory_bytes: int
    memory_mb: float
    numeric_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    boolean_columns: list[str]
    column_profiles: list[ColumnProfile]
    correlations: CorrelationResult
    target_analysis: TargetAnalysisResult | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Return per-column statistics as a DataFrame."""
        if not self.column_profiles:
            return pd.DataFrame()
        return pd.DataFrame([profile.to_dict() for profile in self.column_profiles])

    def to_dict(self) -> dict[str, Any]:
        """Convert dataset profile into a serializable dictionary."""
        return to_serializable(
            {
                "rows": self.rows,
                "columns": self.columns,
                "memory_bytes": self.memory_bytes,
                "memory_mb": round(self.memory_mb, 4),
                "column_types": {
                    "numeric": self.numeric_columns,
                    "categorical": self.categorical_columns,
                    "datetime": self.datetime_columns,
                    "boolean": self.boolean_columns,
                },
                "column_profiles": [cp.to_dict() for cp in self.column_profiles],
                "correlations": self.correlations.to_dict(),
                "target_analysis": (
                    self.target_analysis.to_dict()
                    if self.target_analysis is not None
                    else None
                ),
            }
        )

    def summary(self) -> str:
        """Format a concise human-readable dataset profile summary."""
        lines = [
            "Dataset Information",
            "-------------------",
            f"Rows: {self.rows:,}",
            f"Columns: {self.columns:,}",
            f"Memory usage: {self.memory_mb:.2f} MB",
            (
                f"Feature types: {len(self.numeric_columns)} numeric, "
                f"{len(self.categorical_columns)} categorical/text, "
                f"{len(self.boolean_columns)} boolean, "
                f"{len(self.datetime_columns)} datetime"
            ),
        ]
        if self.target_analysis is not None:
            lines.append("")
            lines.append(self.target_analysis.summary())
        return "\n".join(lines)


class DatasetProfiler:
    """Profiler for dataset structure, summary statistics, correlations, and target."""

    def __init__(
        self,
        *,
        correlation_method: Literal["pearson", "spearman"] = "pearson",
        correlation_threshold: float = 0.85,
        imbalance_ratio_threshold: float = 3.0,
    ) -> None:
        if correlation_method not in ("pearson", "spearman"):
            raise ConfigurationError(
                "'correlation_method' must be 'pearson' or 'spearman'."
            )
        if not (0.0 < correlation_threshold <= 1.0):
            raise ConfigurationError(
                "'correlation_threshold' must be in (0.0, 1.0]."
            )
        if imbalance_ratio_threshold < 1.0:
            raise ConfigurationError(
                "'imbalance_ratio_threshold' must be >= 1.0."
            )
        self.correlation_method: Literal["pearson", "spearman"] = correlation_method
        self.correlation_threshold = correlation_threshold
        self.imbalance_ratio_threshold = imbalance_ratio_threshold

    @staticmethod
    def _classify_column_kind(series: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(series.dtype):
            return "boolean"
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            return "datetime"
        if pd.api.types.is_numeric_dtype(series.dtype):
            return "numeric"
        return "categorical"

    @staticmethod
    def _safe_float(val: Any) -> float | None:
        if val is None or pd.isna(val):
            return None
        fval = float(val)
        return None if (np.isnan(fval) or np.isinf(fval)) else round(fval, 6)

    def _profile_column(self, col_name: str, series: pd.Series) -> tuple[str, ColumnProfile]:
        kind = self._classify_column_kind(series)
        count = int(series.notna().sum())
        missing = int(series.isna().sum())
        unique = int(series.nunique(dropna=True))

        if kind == "numeric":
            non_null = series.dropna().astype(float)
            if len(non_null) > 0:
                q25, med, q75 = non_null.quantile([0.25, 0.5, 0.75]).tolist()
                skew = float(non_null.skew()) if len(non_null) >= 3 else None
                profile = ColumnProfile(
                    column=col_name,
                    dtype=str(series.dtype),
                    kind=kind,
                    count=count,
                    missing=missing,
                    unique=unique,
                    mean=self._safe_float(non_null.mean()),
                    std=self._safe_float(non_null.std(ddof=1)) if len(non_null) > 1 else 0.0,
                    min=self._safe_float(non_null.min()),
                    q25=self._safe_float(q25),
                    median=self._safe_float(med),
                    q75=self._safe_float(q75),
                    max=self._safe_float(non_null.max()),
                    skewness=self._safe_float(skew),
                )
            else:
                profile = ColumnProfile(
                    column=col_name,
                    dtype=str(series.dtype),
                    kind=kind,
                    count=count,
                    missing=missing,
                    unique=unique,
                )
            return kind, profile

        non_null = series.dropna()
        top_value = None
        top_freq = None
        if len(non_null) > 0:
            vc = non_null.value_counts(dropna=True)
            if len(vc) > 0:
                top_value = to_serializable(vc.index[0])
                top_freq = int(vc.iloc[0])

        profile = ColumnProfile(
            column=col_name,
            dtype=str(series.dtype),
            kind=kind,
            count=count,
            missing=missing,
            unique=unique,
            top_value=top_value,
            top_freq=top_freq,
        )
        return kind, profile

    def analyze_correlations(
        self,
        df: pd.DataFrame,
        *,
        exclude_columns: set[str] | None = None,
    ) -> CorrelationResult:
        """Compute feature-to-feature correlation matrix and pairs above threshold."""
        excluded = exclude_columns or set()
        numeric_cols = [
            str(col)
            for col in df.columns
            if str(col) not in excluded
            and pd.api.types.is_numeric_dtype(df[col].dtype)
            and not pd.api.types.is_bool_dtype(df[col].dtype)
        ]

        if len(numeric_cols) < 2:
            return CorrelationResult(
                method=self.correlation_method,
                threshold=self.correlation_threshold,
                numeric_columns=numeric_cols,
                high_correlation_pairs=[],
                correlation_matrix=pd.DataFrame(),
            )

        corr_matrix = df[numeric_cols].corr(method=self.correlation_method)
        pairs: list[CorrelationPair] = []
        for i, col_i in enumerate(numeric_cols):
            for j in range(i + 1, len(numeric_cols)):
                col_j = numeric_cols[j]
                val = corr_matrix.iloc[i, j]
                if pd.notna(val) and abs(float(val)) >= self.correlation_threshold:
                    pairs.append(
                        CorrelationPair(
                            feature_1=col_i,
                            feature_2=col_j,
                            correlation=round(float(val), 6),
                            method=self.correlation_method,
                        )
                    )

        pairs.sort(key=lambda item: abs(item.correlation), reverse=True)
        return CorrelationResult(
            method=self.correlation_method,
            threshold=self.correlation_threshold,
            numeric_columns=numeric_cols,
            high_correlation_pairs=pairs,
            correlation_matrix=corr_matrix,
        )

    def analyze_target(
        self,
        df: pd.DataFrame,
        target: str,
        *,
        task: str | None = None,
    ) -> TargetAnalysisResult:
        """Analyze target distribution, class imbalance, or numeric spread."""
        validate_column_exists(df, target, name="target")
        series = df[target]
        total_count = int(len(series))
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        unique_count = int(non_null.nunique())

        inferred_task = infer_task_type(series, task=task) if len(non_null) > 0 else "classification"
        class_counts: dict[str, int] = {}
        class_pcts: dict[str, float] = {}
        imbalance_ratio: float | None = None
        is_imbalanced = False
        numeric_summary: dict[str, float | None] = {}

        if inferred_task == "classification":
            vc = non_null.value_counts(dropna=True)
            denom = max(int(len(non_null)), 1)
            for label, count in vc.items():
                key = str(label)
                class_counts[key] = int(count)
                class_pcts[key] = round(int(count) / denom * 100.0, 4)
            if len(vc) >= 2 and int(vc.iloc[-1]) > 0:
                imbalance_ratio = round(float(vc.iloc[0]) / float(vc.iloc[-1]), 4)
                is_imbalanced = imbalance_ratio >= self.imbalance_ratio_threshold
        else:
            nums = non_null.astype(float)
            if len(nums) > 0:
                numeric_summary = {
                    "mean": self._safe_float(nums.mean()),
                    "std": self._safe_float(nums.std(ddof=1)) if len(nums) > 1 else 0.0,
                    "min": self._safe_float(nums.min()),
                    "median": self._safe_float(nums.median()),
                    "max": self._safe_float(nums.max()),
                    "skewness": self._safe_float(nums.skew()) if len(nums) >= 3 else None,
                }

        return TargetAnalysisResult(
            target_column=target,
            task_type=inferred_task,
            total_count=total_count,
            missing_count=missing_count,
            unique_count=unique_count,
            class_counts=class_counts,
            class_percentages=class_pcts,
            imbalance_ratio=imbalance_ratio,
            is_imbalanced=is_imbalanced,
            numeric_summary=numeric_summary,
        )

    def profile(
        self,
        data: pd.DataFrame,
        *,
        target: str | None = None,
        task: str | None = None,
    ) -> DatasetProfileResult:
        """Profile dataset structure, column statistics, correlations, and target."""
        df = ensure_dataframe(data)
        if target is not None:
            validate_column_exists(df, target, name="target")

        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        datetime_cols: list[str] = []
        boolean_cols: list[str] = []
        profiles: list[ColumnProfile] = []

        for col in df.columns:
            col_name = str(col)
            kind, prof = self._profile_column(col_name, df[col])
            profiles.append(prof)
            if kind == "numeric":
                numeric_cols.append(col_name)
            elif kind == "boolean":
                boolean_cols.append(col_name)
            elif kind == "datetime":
                datetime_cols.append(col_name)
            else:
                categorical_cols.append(col_name)

        mem_bytes = int(df.memory_usage(deep=False).sum())
        correlations = self.analyze_correlations(
            df,
            exclude_columns={target} if target is not None else None,
        )
        target_res = (
            self.analyze_target(df, target, task=task)
            if target is not None
            else None
        )

        return DatasetProfileResult(
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            memory_bytes=mem_bytes,
            memory_mb=mem_bytes / (1024.0 * 1024.0),
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            datetime_columns=datetime_cols,
            boolean_columns=boolean_cols,
            column_profiles=profiles,
            correlations=correlations,
            target_analysis=target_res,
        )


def profile_dataset(
    data: pd.DataFrame,
    *,
    target: str | None = None,
    task: str | None = None,
    correlation_method: Literal["pearson", "spearman"] = "pearson",
    correlation_threshold: float = 0.85,
) -> DatasetProfileResult:
    """Profile a dataset and optionally analyze its target column."""
    return DatasetProfiler(
        correlation_method=correlation_method,
        correlation_threshold=correlation_threshold,
    ).profile(data, target=target, task=task)
