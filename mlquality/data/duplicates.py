"""Duplicate row detection for tabular datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    ensure_dataframe,
    to_serializable,
    validate_columns_subset,
)


@dataclass
class DuplicateResult(BaseResult):
    """Structured result from duplicate row analysis."""

    total_rows: int
    duplicate_count: int
    duplicate_percentage: float
    unique_row_count: int
    exact_duplicate_groups: int
    subset: list[str] | None
    keep: str | bool
    sample_duplicate_indices: list[Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert duplicate analysis result into a serializable dictionary."""
        return to_serializable(
            {
                "total_rows": self.total_rows,
                "duplicate_count": self.duplicate_count,
                "duplicate_percentage": round(self.duplicate_percentage, 4),
                "unique_row_count": self.unique_row_count,
                "exact_duplicate_groups": self.exact_duplicate_groups,
                "subset": self.subset,
                "keep": self.keep,
                "sample_duplicate_indices": self.sample_duplicate_indices,
            }
        )

    def summary(self) -> str:
        """Return a concise human-readable duplicate summary."""
        scope = ", ".join(self.subset) if self.subset else "all columns"
        lines = [
            "Duplicate Rows",
            "--------------",
            f"Total duplicates: {self.duplicate_count:,} ({self.duplicate_percentage:.2f}%)",
            f"Unique rows: {self.unique_row_count:,} / {self.total_rows:,}",
            f"Duplicate groups: {self.exact_duplicate_groups:,} (scope: {scope})",
        ]
        return "\n".join(lines)


class DuplicateDetector:
    """Configurable detector for exact and subset-based duplicate rows."""

    def __init__(
        self,
        *,
        subset: Sequence[str] | None = None,
        keep: Literal["first", "last"] | bool = "first",
        max_sample_indices: int = 100,
    ) -> None:
        if keep not in ("first", "last", False):
            raise ConfigurationError("'keep' must be 'first', 'last', or False.")
        if max_sample_indices < 0:
            raise ConfigurationError("'max_sample_indices' must be non-negative.")
        self.subset = list(subset) if subset is not None else None
        self.keep = keep
        self.max_sample_indices = max_sample_indices

    def detect(self, data: pd.DataFrame) -> DuplicateResult:
        """Detect duplicate rows in ``data`` without modifying it."""
        df = ensure_dataframe(data)
        cols = validate_columns_subset(df, self.subset) if self.subset is not None else None

        dup_mask = df.duplicated(subset=cols, keep=self.keep)
        duplicate_count = int(dup_mask.sum())
        total_rows = int(df.shape[0])
        dup_pct = (duplicate_count / total_rows * 100.0) if total_rows > 0 else 0.0

        if duplicate_count > 0:
            all_dup_mask = df.duplicated(subset=cols, keep=False)
            target_df = df.loc[all_dup_mask, cols] if cols is not None else df.loc[all_dup_mask]
            exact_groups = int(len(target_df.drop_duplicates()))
            sample_indices = df.index[dup_mask][: self.max_sample_indices].tolist()
        else:
            exact_groups = 0
            sample_indices = []

        # Unique rows when keeping one representative per group
        if self.keep is False:
            unique_rows = int((~df.duplicated(subset=cols, keep="first")).sum())
        else:
            unique_rows = total_rows - duplicate_count

        return DuplicateResult(
            total_rows=total_rows,
            duplicate_count=duplicate_count,
            duplicate_percentage=round(dup_pct, 4),
            unique_row_count=unique_rows,
            exact_duplicate_groups=exact_groups,
            subset=cols,
            keep=self.keep,
            sample_duplicate_indices=sample_indices,
        )


def detect_duplicates(
    data: pd.DataFrame,
    *,
    subset: Sequence[str] | None = None,
    keep: Literal["first", "last"] | bool = "first",
    max_sample_indices: int = 100,
) -> DuplicateResult:
    """Detect duplicate rows in a dataset."""
    return DuplicateDetector(
        subset=subset,
        keep=keep,
        max_sample_indices=max_sample_indices,
    ).detect(data)
