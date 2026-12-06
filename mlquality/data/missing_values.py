"""Missing value analysis for tabular datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    ensure_dataframe,
    to_serializable,
    validate_columns_subset,
)


@dataclass(frozen=True)
class ColumnMissingInfo:
    """Missing-value statistics for a single column."""

    column: str
    missing_count: int
    missing_percentage: float
    dtype: str
    severity: str

    def to_dict(self) -> dict[str, Any]:
        """Convert column missing info to a dictionary."""
        return {
            "column": self.column,
            "missing_count": self.missing_count,
            "missing_percentage": self.missing_percentage,
            "dtype": self.dtype,
            "severity": self.severity,
        }


@dataclass
class MissingValueResult(BaseResult):
    """Structured result from missing-value analysis."""

    total_rows: int
    total_columns: int
    total_cells: int
    total_missing: int
    overall_missing_percentage: float
    columns_with_missing: int
    column_details: list[ColumnMissingInfo]

    def to_dataframe(self) -> pd.DataFrame:
        """Return per-column missing-value metrics as a DataFrame."""
        if not self.column_details:
            return pd.DataFrame(
                columns=[
                    "column",
                    "missing_count",
                    "missing_percentage",
                    "dtype",
                    "severity",
                ]
            )
        return pd.DataFrame([item.to_dict() for item in self.column_details])

    def missing_columns(self) -> list[ColumnMissingInfo]:
        """Return only columns that contain at least one missing value."""
        return [item for item in self.column_details if item.missing_count > 0]

    def to_dict(self) -> dict[str, Any]:
        """Convert the full missing-value result to a serializable dictionary."""
        return to_serializable(
            {
                "total_rows": self.total_rows,
                "total_columns": self.total_columns,
                "total_cells": self.total_cells,
                "total_missing": self.total_missing,
                "overall_missing_percentage": round(self.overall_missing_percentage, 4),
                "columns_with_missing": self.columns_with_missing,
                "columns": [item.to_dict() for item in self.column_details],
            }
        )

    def summary(self) -> str:
        """Format a concise human-readable missing-value summary."""
        lines = [
            "Missing Values",
            "--------------",
            (
                f"Total missing cells: {self.total_missing:,} / {self.total_cells:,} "
                f"({self.overall_missing_percentage:.2f}%)"
            ),
            f"Columns with missing values: {self.columns_with_missing} / {self.total_columns}",
        ]
        affected = self.missing_columns()
        if not affected:
            lines.append("No missing values detected.")
        else:
            for item in affected:
                lines.append(
                    f"  {item.column:<20} {item.missing_count:>6,} "
                    f"({item.missing_percentage:.2f}%) [{item.severity}]"
                )
        return "\n".join(lines)


class MissingValueAnalyzer:
    """Configurable analyzer for detecting missing values across dataset columns."""

    def __init__(
        self,
        *,
        warn_threshold: float = 0.05,
        critical_threshold: float = 0.30,
    ) -> None:
        if not (0.0 <= warn_threshold <= 1.0) or not (0.0 <= critical_threshold <= 1.0):
            raise ConfigurationError(
                "'warn_threshold' and 'critical_threshold' must be between 0.0 and 1.0."
            )
        if warn_threshold > critical_threshold:
            raise ConfigurationError(
                "'warn_threshold' cannot exceed 'critical_threshold'."
            )
        self.warn_threshold = warn_threshold
        self.critical_threshold = critical_threshold

    def _classify_severity(self, ratio: float) -> str:
        if ratio == 0.0:
            return "none"
        if ratio >= self.critical_threshold:
            return "critical"
        if ratio >= self.warn_threshold:
            return "warning"
        return "low"

    def analyze(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
    ) -> MissingValueResult:
        """Analyze missing values in ``data`` without mutating it."""
        df = ensure_dataframe(data)
        target_cols = validate_columns_subset(df, columns)
        subset_df = df[target_cols] if columns is not None else df

        total_rows = int(subset_df.shape[0])
        total_columns = int(subset_df.shape[1])
        total_cells = total_rows * total_columns

        null_counts = subset_df.isna().sum()
        details: list[ColumnMissingInfo] = []
        for col in target_cols:
            count = int(null_counts[col])
            ratio = count / total_rows if total_rows > 0 else 0.0
            details.append(
                ColumnMissingInfo(
                    column=str(col),
                    missing_count=count,
                    missing_percentage=round(ratio * 100.0, 4),
                    dtype=str(subset_df[col].dtype),
                    severity=self._classify_severity(ratio),
                )
            )

        details.sort(key=lambda item: item.missing_count, reverse=True)
        total_missing = sum(item.missing_count for item in details)
        overall_pct = (total_missing / total_cells * 100.0) if total_cells > 0 else 0.0
        cols_with_missing = sum(1 for item in details if item.missing_count > 0)

        return MissingValueResult(
            total_rows=total_rows,
            total_columns=total_columns,
            total_cells=total_cells,
            total_missing=total_missing,
            overall_missing_percentage=round(overall_pct, 4),
            columns_with_missing=cols_with_missing,
            column_details=details,
        )


def analyze_missing_values(
    data: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    warn_threshold: float = 0.05,
    critical_threshold: float = 0.30,
) -> MissingValueResult:
    """Analyze missing values in a dataset using default or custom thresholds."""
    return MissingValueAnalyzer(
        warn_threshold=warn_threshold,
        critical_threshold=critical_threshold,
    ).analyze(data, columns=columns)
