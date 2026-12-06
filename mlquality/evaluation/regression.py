"""Regression evaluation metrics and residual summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from mlquality.utils.exceptions import DataValidationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import to_serializable


@dataclass
class RegressionMetricsResult(BaseResult):
    """Structured regression performance metrics and residual statistics."""

    mae: float
    mse: float
    rmse: float
    r2: float
    explained_variance: float
    median_ae: float
    max_error: float
    mape: float | None
    residual_mean: float
    residual_std: float
    residual_min: float
    residual_max: float
    residuals: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Convert regression metrics into a serializable dictionary."""
        return to_serializable(
            {
                "mae": round(self.mae, 6),
                "mse": round(self.mse, 6),
                "rmse": round(self.rmse, 6),
                "r2": round(self.r2, 6),
                "explained_variance": round(self.explained_variance, 6),
                "median_ae": round(self.median_ae, 6),
                "max_error": round(self.max_error, 6),
                "mape": round(self.mape, 6) if self.mape is not None else None,
                "residuals": {
                    "mean": round(self.residual_mean, 6),
                    "std": round(self.residual_std, 6),
                    "min": round(self.residual_min, 6),
                    "max": round(self.residual_max, 6),
                },
            }
        )

    def summary(self) -> str:
        """Format regression metrics into a readable summary."""
        lines = [
            "Regression Metrics",
            "------------------",
            f"MAE:                {self.mae:.4f}",
            f"MSE:                {self.mse:.4f}",
            f"RMSE:               {self.rmse:.4f}",
            f"R2:                 {self.r2:.4f}",
            f"Explained Variance: {self.explained_variance:.4f}",
            f"Median AE:          {self.median_ae:.4f}",
            f"Max Error:          {self.max_error:.4f}",
        ]
        if self.mape is not None:
            lines.append(f"MAPE (%):           {self.mape:.2f}%")
        else:
            lines.append("MAPE (%):           N/A (zero values in y_true)")
        lines.append(
            f"Residuals:          mean={self.residual_mean:.4f}, std={self.residual_std:.4f}"
        )
        return "\n".join(lines)


def evaluate_regression(y_true: Any, y_pred: Any) -> RegressionMetricsResult:
    """Compute core regression metrics and residual distribution statistics."""
    try:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"Regression targets and predictions must be numeric: {exc}"
        ) from exc

    if y_t.ndim != 1 or y_p.ndim != 1:
        raise DataValidationError(
            "'y_true' and 'y_pred' must be 1-dimensional arrays."
        )
    if len(y_t) == 0:
        raise DataValidationError("'y_true' and 'y_pred' cannot be empty.")
    if len(y_t) != len(y_p):
        raise DataValidationError(
            f"Mismatched lengths: y_true has {len(y_t)} samples, "
            f"but y_pred has {len(y_p)}."
        )
    if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(y_p))):
        raise DataValidationError(
            "'y_true' and 'y_pred' must contain only finite numeric values."
        )

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    exp_var = float(explained_variance_score(y_t, y_p))
    med_ae = float(median_absolute_error(y_t, y_p))
    m_err = float(max_error(y_t, y_p))

    non_zero_mask = y_t != 0
    if np.all(non_zero_mask):
        mape: float | None = float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)
    else:
        mape = None

    residuals = y_t - y_p
    return RegressionMetricsResult(
        mae=mae,
        mse=mse,
        rmse=rmse,
        r2=r2,
        explained_variance=exp_var,
        median_ae=med_ae,
        max_error=m_err,
        mape=mape,
        residual_mean=float(np.mean(residuals)),
        residual_std=float(np.std(residuals)),
        residual_min=float(np.min(residuals)),
        residual_max=float(np.max(residuals)),
        residuals=residuals,
    )
