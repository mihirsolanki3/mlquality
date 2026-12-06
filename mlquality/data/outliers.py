"""Statistical outlier detection for numerical features.

Outlier detection reports statistical observations and the method used rather
than automatically classifying unusual values as errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    ensure_dataframe,
    to_serializable,
    validate_columns_subset,
)

OutlierMethod = Literal["iqr", "zscore", "modified_zscore"]


@dataclass(frozen=True)
class ColumnOutlierInfo:
    """Statistical outlier summary for a single numerical column."""

    column: str
    method: str
    non_null_count: int
    outlier_count: int
    outlier_percentage: float
    lower_bound: float | None
    upper_bound: float | None
    min_outlier: float | None
    max_outlier: float | None
    sample_indices: list[Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert column outlier details into a dictionary."""
        return {
            "column": self.column,
            "method": self.method,
            "non_null_count": self.non_null_count,
            "outlier_count": self.outlier_count,
            "outlier_percentage": self.outlier_percentage,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "min_outlier": self.min_outlier,
            "max_outlier": self.max_outlier,
            "sample_indices": self.sample_indices,
        }


@dataclass
class OutlierResult(BaseResult):
    """Structured result from numerical outlier detection."""

    method: str
    threshold: float
    total_rows: int
    columns_analyzed: int
    total_outlier_observations: int
    column_details: list[ColumnOutlierInfo]
    note: str = (
        "Outliers indicate statistically unusual observations under the chosen method "
        "and are not automatically classified as data errors."
    )

    def to_dataframe(self) -> pd.DataFrame:
        """Return per-column outlier metrics as a DataFrame."""
        if not self.column_details:
            return pd.DataFrame(
                columns=[
                    "column",
                    "method",
                    "non_null_count",
                    "outlier_count",
                    "outlier_percentage",
                    "lower_bound",
                    "upper_bound",
                    "min_outlier",
                    "max_outlier",
                ]
            )
        rows = []
        for item in self.column_details:
            row = item.to_dict()
            row.pop("sample_indices", None)
            rows.append(row)
        return pd.DataFrame(rows)

    def columns_with_outliers(self) -> list[ColumnOutlierInfo]:
        """Return columns that have at least one potential outlier."""
        return [item for item in self.column_details if item.outlier_count > 0]

    def to_dict(self) -> dict[str, Any]:
        """Convert outlier result into a serializable dictionary."""
        return to_serializable(
            {
                "method": self.method,
                "threshold": self.threshold,
                "total_rows": self.total_rows,
                "columns_analyzed": self.columns_analyzed,
                "total_outlier_observations": self.total_outlier_observations,
                "note": self.note,
                "columns": [item.to_dict() for item in self.column_details],
            }
        )

    def summary(self) -> str:
        """Format a concise human-readable outlier summary."""
        lines = [
            f"Outlier Analysis (method={self.method}, threshold={self.threshold})",
            "----------------",
        ]
        affected = self.columns_with_outliers()
        if self.columns_analyzed == 0:
            lines.append("No numeric columns available for outlier analysis.")
        elif not affected:
            lines.append(
                f"No potential statistical outliers detected across {self.columns_analyzed} numeric columns."
            )
        else:
            for item in affected:
                lines.append(
                    f"  {item.column:<20} {item.outlier_count:>5,} potential outliers "
                    f"({item.outlier_percentage:.2f}%)"
                )
        lines.append(f"Note: {self.note}")
        return "\n".join(lines)


class OutlierDetector:
    """Configurable numerical outlier detector supporting IQR, Z-score, and MAD."""

    DEFAULT_THRESHOLDS: dict[str, float] = {
        "iqr": 1.5,
        "zscore": 3.0,
        "modified_zscore": 3.5,
    }

    def __init__(
        self,
        *,
        method: OutlierMethod = "iqr",
        threshold: float | None = None,
        max_sample_indices: int = 25,
    ) -> None:
        normalized = method.lower()
        if normalized not in self.DEFAULT_THRESHOLDS:
            raise ConfigurationError(
                f"Unsupported outlier method '{method}'. "
                f"Choose from {sorted(self.DEFAULT_THRESHOLDS)}."
            )
        resolved_threshold = (
            self.DEFAULT_THRESHOLDS[normalized] if threshold is None else float(threshold)
        )
        if resolved_threshold <= 0:
            raise ConfigurationError("'threshold' must be strictly positive.")
        if max_sample_indices < 0:
            raise ConfigurationError("'max_sample_indices' must be non-negative.")

        self.method: OutlierMethod = normalized  # type: ignore[assignment]
        self.threshold = resolved_threshold
        self.max_sample_indices = max_sample_indices

    def _compute_bounds_and_mask(
        self, series: pd.Series
    ) -> tuple[pd.Series, float | None, float | None]:
        values = series.astype(float)
        if self.method == "iqr":
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - self.threshold * iqr
            upper = q3 + self.threshold * iqr
            mask = (values < lower) | (values > upper)
            return mask, lower, upper

        if self.method == "zscore":
            mean = float(values.mean())
            std = float(values.std(ddof=0))
            if std == 0.0 or np.isnan(std):
                return pd.Series(False, index=values.index), mean, mean
            lower = mean - self.threshold * std
            upper = mean + self.threshold * std
            z = (values - mean).abs() / std
            return z > self.threshold, lower, upper

        # modified_zscore (Iglewicz and Hoaglin)
        median = float(values.median())
        mad = float((values - median).abs().median())
        if mad == 0.0 or np.isnan(mad):
            return pd.Series(False, index=values.index), median, median
        scale = 0.6745
        mod_z = scale * (values - median).abs() / mad
        delta = self.threshold * mad / scale
        return mod_z > self.threshold, median - delta, median + delta

    def detect(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> OutlierResult:
        """Detect potential statistical outliers in numeric columns of ``data``."""
        df = ensure_dataframe(data)
        selected_cols = validate_columns_subset(df, columns)
        numeric_cols = [
            col
            for col in selected_cols
            if pd.api.types.is_numeric_dtype(df[col].dtype)
            and not pd.api.types.is_bool_dtype(df[col].dtype)
        ]

        details: list[ColumnOutlierInfo] = []
        for col in numeric_cols:
            non_null = df[col].dropna()
            non_null_count = int(len(non_null))
            if non_null_count < 4:
                details.append(
                    ColumnOutlierInfo(
                        column=col,
                        method=self.method,
                        non_null_count=non_null_count,
                        outlier_count=0,
                        outlier_percentage=0.0,
                        lower_bound=None,
                        upper_bound=None,
                        min_outlier=None,
                        max_outlier=None,
                        sample_indices=[],
                    )
                )
                continue

            mask, lower, upper = self._compute_bounds_and_mask(non_null)
            outlier_vals = non_null[mask]
            outlier_count = int(len(outlier_vals))
            pct = (outlier_count / non_null_count * 100.0) if non_null_count > 0 else 0.0
            details.append(
                ColumnOutlierInfo(
                    column=col,
                    method=self.method,
                    non_null_count=non_null_count,
                    outlier_count=outlier_count,
                    outlier_percentage=round(pct, 4),
                    lower_bound=round(lower, 6) if lower is not None else None,
                    upper_bound=round(upper, 6) if upper is not None else None,
                    min_outlier=float(outlier_vals.min()) if outlier_count > 0 else None,
                    max_outlier=float(outlier_vals.max()) if outlier_count > 0 else None,
                    sample_indices=outlier_vals.index[: self.max_sample_indices].tolist(),
                )
            )

        details.sort(key=lambda item: item.outlier_count, reverse=True)
        total_outliers = sum(item.outlier_count for item in details)

        return OutlierResult(
            method=self.method,
            threshold=self.threshold,
            total_rows=int(df.shape[0]),
            columns_analyzed=len(numeric_cols),
            total_outlier_observations=total_outliers,
            column_details=details,
        )


def detect_outliers(
    data: pd.DataFrame,
    *,
    method: OutlierMethod = "iqr",
    threshold: float | None = None,
    columns: Sequence[str] | None = None,
    max_sample_indices: int = 25,
) -> OutlierResult:
    """Detect potential numerical outliers using IQR, Z-score, or Modified Z-score."""
    return OutlierDetector(
        method=method,
        threshold=threshold,
        max_sample_indices=max_sample_indices,
    ).detect(data, columns=columns)
