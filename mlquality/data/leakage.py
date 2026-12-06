"""Heuristic data leakage risk checks.

Heuristic checks flag suspicious target-related patterns as warnings for
developer review; no automated check can guarantee detection of all leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import (
    ensure_dataframe,
    to_serializable,
    validate_column_exists,
)


@dataclass(frozen=True)
class LeakageWarning:
    """A single heuristic leakage warning for a feature column."""

    column: str
    risk_type: str
    severity: str
    score: float | None
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert warning to a dictionary."""
        return {
            "column": self.column,
            "risk_type": self.risk_type,
            "severity": self.severity,
            "score": self.score,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class LeakageRiskResult(BaseResult):
    """Structured result from heuristic leakage risk screening."""

    target_column: str | None
    features_checked: int
    warnings: list[LeakageWarning]
    disclaimer: str = (
        "Heuristic screening highlights suspicious statistical or naming patterns only. "
        "It cannot guarantee detection of temporal, pipeline, or domain leakage."
    )

    @property
    def has_risks(self) -> bool:
        """Return True when one or more heuristic warnings were triggered."""
        return len(self.warnings) > 0

    def to_dataframe(self) -> pd.DataFrame:
        """Return leakage warnings as a DataFrame."""
        if not self.warnings:
            return pd.DataFrame(
                columns=["column", "risk_type", "severity", "score", "message"]
            )
        return pd.DataFrame(
            [
                {
                    "column": w.column,
                    "risk_type": w.risk_type,
                    "severity": w.severity,
                    "score": w.score,
                    "message": w.message,
                }
                for w in self.warnings
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert leakage result into a serializable dictionary."""
        return to_serializable(
            {
                "target_column": self.target_column,
                "features_checked": self.features_checked,
                "has_risks": self.has_risks,
                "warnings": [w.to_dict() for w in self.warnings],
                "disclaimer": self.disclaimer,
            }
        )

    def summary(self) -> str:
        """Return a concise human-readable leakage screening summary."""
        lines = [
            f"Leakage Risk Check (target={self.target_column or 'N/A'})",
            "------------------",
        ]
        if self.target_column is None:
            lines.append("Skipped target-based leakage checks (no target column provided).")
        elif not self.warnings:
            lines.append(
                f"No obvious heuristic leakage patterns detected across {self.features_checked} features."
            )
        else:
            for warn in self.warnings:
                lines.append(
                    f"  [{warn.severity.upper()}] {warn.column} ({warn.risk_type}): {warn.message}"
                )
        lines.append(f"Note: {self.disclaimer}")
        return "\n".join(lines)


class LeakageChecker:
    """Heuristic analyzer for potential target leakage and memorization risks."""

    SUSPICIOUS_NAME_TOKENS = (
        "target",
        "label",
        "outcome",
        "ground_truth",
        "y_true",
        "actual",
        "leak",
        "future",
        "post_",
        "after_",
        "prediction",
        "predicted",
    )

    def __init__(
        self,
        *,
        correlation_threshold: float = 0.95,
        categorical_purity_threshold: float = 0.98,
        id_uniqueness_threshold: float = 0.98,
    ) -> None:
        if not (0.5 <= correlation_threshold <= 1.0):
            raise ConfigurationError("'correlation_threshold' must be in [0.5, 1.0].")
        if not (0.5 <= categorical_purity_threshold <= 1.0):
            raise ConfigurationError("'categorical_purity_threshold' must be in [0.5, 1.0].")
        if not (0.5 <= id_uniqueness_threshold <= 1.0):
            raise ConfigurationError("'id_uniqueness_threshold' must be in [0.5, 1.0].")

        self.correlation_threshold = correlation_threshold
        self.categorical_purity_threshold = categorical_purity_threshold
        self.id_uniqueness_threshold = id_uniqueness_threshold

    def check(
        self,
        data: pd.DataFrame,
        target: str | None = None,
    ) -> LeakageRiskResult:
        """Screen ``data`` for heuristic target-leakage indicators."""
        df = ensure_dataframe(data)
        if target is None:
            return LeakageRiskResult(
                target_column=None,
                features_checked=0,
                warnings=[],
            )

        validate_column_exists(df, target, name="target")
        feature_cols = [str(c) for c in df.columns if str(c) != target]
        warnings_list: list[LeakageWarning] = []

        target_series = df[target]
        target_is_numeric = pd.api.types.is_numeric_dtype(
            target_series.dtype
        ) and not pd.api.types.is_bool_dtype(target_series.dtype)
        # Encode binary/categorical target numerically when possible for correlation check
        if target_is_numeric:
            target_numeric = target_series.astype(float)
        else:
            non_null_target = target_series.dropna()
            if non_null_target.nunique() == 2:
                codes, _ = pd.factorize(target_series)
                target_numeric = pd.Series(
                    np.where(codes == -1, np.nan, codes.astype(float)),
                    index=df.index,
                )
            else:
                target_numeric = None

        for col in feature_cols:
            series = df[col]
            col_lower = col.lower()

            # 1. Exact duplicate of target column
            valid_mask = series.notna() & target_series.notna()
            if int(valid_mask.sum()) >= 10:
                try:
                    if series[valid_mask].astype(str).equals(
                        target_series[valid_mask].astype(str)
                    ):
                        warnings_list.append(
                            LeakageWarning(
                                column=col,
                                risk_type="identical_to_target",
                                severity="high",
                                score=1.0,
                                message=(
                                    f"Values in '{col}' match target '{target}' identically."
                                ),
                            )
                        )
                        continue
                except Exception:
                    pass

            # 2. Suspicious column naming
            matched_tokens = [
                tok for tok in self.SUSPICIOUS_NAME_TOKENS if tok in col_lower
            ]
            if matched_tokens:
                warnings_list.append(
                    LeakageWarning(
                        column=col,
                        risk_type="suspicious_column_name",
                        severity="medium",
                        score=None,
                        message=(
                            f"Column name contains leakage-associated token(s): "
                            f"{', '.join(matched_tokens)}."
                        ),
                        details={"matched_tokens": matched_tokens},
                    )
                )

            # 3. High numeric correlation with target
            if (
                target_numeric is not None
                and pd.api.types.is_numeric_dtype(series.dtype)
                and not pd.api.types.is_bool_dtype(series.dtype)
            ):
                pair = pd.DataFrame({"x": series.astype(float), "y": target_numeric}).dropna()
                if len(pair) >= 10 and pair["x"].nunique() > 1 and pair["y"].nunique() > 1:
                    corr = float(pair["x"].corr(pair["y"]))
                    if not np.isnan(corr) and abs(corr) >= self.correlation_threshold:
                        warnings_list.append(
                            LeakageWarning(
                                column=col,
                                risk_type="near_perfect_target_correlation",
                                severity="high",
                                score=round(abs(corr), 4),
                                message=(
                                    f"Suspiciously high correlation with '{target}' "
                                    f"(r={corr:.4f})."
                                ),
                                details={"correlation": round(corr, 6)},
                            )
                        )

            # 4. Categorical / discrete feature deterministically mapping to target
            non_null_pair = df[[col, target]].dropna()
            if len(non_null_pair) >= 20:
                n_unique_feat = int(non_null_pair[col].nunique())
                n_unique_target = int(non_null_pair[target].nunique())
                if 2 <= n_unique_feat <= min(100, len(non_null_pair) // 3) and n_unique_target >= 2:
                    grouped = non_null_pair.groupby(col, observed=True)[target]
                    purities = grouped.apply(
                        lambda s: float(s.value_counts(normalize=True).iloc[0])
                    )
                    counts = grouped.size()
                    weighted_purity = float((purities * counts).sum() / counts.sum())
                    if weighted_purity >= self.categorical_purity_threshold:
                        warnings_list.append(
                            LeakageWarning(
                                column=col,
                                risk_type="deterministic_target_mapping",
                                severity="high",
                                score=round(weighted_purity, 4),
                                message=(
                                    f"Categories in '{col}' predict '{target}' with "
                                    f"{weighted_purity * 100:.1f}% conditional purity."
                                ),
                                details={"weighted_purity": round(weighted_purity, 4)},
                            )
                        )

                # 5. Potential unique identifier memorization risk
                uniq_ratio = n_unique_feat / len(non_null_pair)
                if (
                    uniq_ratio >= self.id_uniqueness_threshold
                    and (
                        series.dtype == object
                        or pd.api.types.is_string_dtype(series.dtype)
                        or pd.api.types.is_integer_dtype(series.dtype)
                    )
                ):
                    warnings_list.append(
                        LeakageWarning(
                            column=col,
                            risk_type="high_uniqueness_identifier_risk",
                            severity="low",
                            score=round(uniq_ratio, 4),
                            message=(
                                f"Column is {uniq_ratio * 100:.1f}% unique; verify it is not "
                                "an identifier that could cause memorization."
                            ),
                            details={"uniqueness_ratio": round(uniq_ratio, 4)},
                        )
                    )

        return LeakageRiskResult(
            target_column=target,
            features_checked=len(feature_cols),
            warnings=warnings_list,
        )


def check_leakage_risks(
    data: pd.DataFrame,
    target: str | None = None,
    *,
    correlation_threshold: float = 0.95,
    categorical_purity_threshold: float = 0.98,
    id_uniqueness_threshold: float = 0.98,
) -> LeakageRiskResult:
    """Run heuristic target-leakage risk checks on a dataset."""
    return LeakageChecker(
        correlation_threshold=correlation_threshold,
        categorical_purity_threshold=categorical_purity_threshold,
        id_uniqueness_threshold=id_uniqueness_threshold,
    ).check(data, target=target)
