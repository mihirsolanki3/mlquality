"""Input validation and inference helpers for mlquality."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor

from mlquality.utils.exceptions import (
    ConfigurationError,
    DataValidationError,
    ModelEvaluationError,
)

TaskType = Literal["classification", "regression"]


def ensure_dataframe(
    data: Any,
    *,
    allow_empty: bool = False,
    copy: bool = False,
    name: str = "data",
) -> pd.DataFrame:
    """Validate and normalize tabular input into a pandas DataFrame.

    Parameters
    ----------
    data:
        Input pandas DataFrame, dictionary of columns, or 2D array-like.
    allow_empty:
        Whether an empty DataFrame (0 rows or 0 columns) is permitted.
    copy:
        Whether to explicitly copy an existing DataFrame. Defaults to False
        to avoid unnecessary memory overhead on large datasets.
    name:
        Human-readable parameter name for error messages.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame.
    """
    if isinstance(data, pd.DataFrame):
        df = data.copy() if copy else data
    elif isinstance(data, Mapping):
        try:
            df = pd.DataFrame(data)
        except Exception as exc:
            raise DataValidationError(
                f"Could not convert '{name}' mapping to a pandas DataFrame: {exc}"
            ) from exc
    elif isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise DataValidationError(
                f"'{name}' array must be 2-dimensional, got {data.ndim}D."
            )
        cols = [f"feature_{i}" for i in range(data.shape[1])]
        df = pd.DataFrame(data, columns=cols)
    else:
        raise DataValidationError(
            f"'{name}' must be a pandas DataFrame, mapping, or 2D numpy array; "
            f"got {type(data).__name__}."
        )

    if not allow_empty and (df.shape[0] == 0 or df.shape[1] == 0):
        raise DataValidationError(
            f"'{name}' cannot be empty (shape={df.shape})."
        )

    return df


def validate_column_exists(
    df: pd.DataFrame,
    column: str,
    *,
    name: str = "column",
) -> str:
    """Ensure a named column exists in the DataFrame."""
    if not isinstance(column, str) or not column:
        raise ConfigurationError(f"'{name}' must be a non-empty column name string.")
    if column not in df.columns:
        available = ", ".join(map(str, df.columns[:15]))
        suffix = "..." if len(df.columns) > 15 else ""
        raise DataValidationError(
            f"Column '{column}' ({name}) not found in DataFrame. "
            f"Available columns: [{available}{suffix}]."
        )
    return column


def validate_columns_subset(
    df: pd.DataFrame,
    columns: Sequence[str] | None,
    *,
    name: str = "columns",
) -> list[str]:
    """Validate an optional sequence of column names, defaulting to all columns."""
    if columns is None:
        return [str(col) for col in df.columns]
    if isinstance(columns, str):
        raise ConfigurationError(
            f"'{name}' must be a sequence of column names, not a single string."
        )
    resolved: list[str] = []
    for col in columns:
        validate_column_exists(df, col, name=name)
        if col not in resolved:
            resolved.append(col)
    if not resolved:
        raise ConfigurationError(f"'{name}' cannot be empty when specified.")
    return resolved


def validate_features_and_target(
    X: Any,
    y: Any | None = None,
    *,
    allow_empty: bool = False,
) -> tuple[Any, np.ndarray | pd.Series | None]:
    """Validate feature matrix ``X`` and optional target vector ``y``.

    Preserves DataFrame/array types without unnecessary copies while checking
    dimensionality and sample alignment.
    """
    if X is None:
        raise DataValidationError("Feature matrix 'X' cannot be None.")

    if isinstance(X, pd.DataFrame):
        n_samples = X.shape[0]
        n_features = X.shape[1]
    else:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise DataValidationError(
                f"Feature matrix 'X' must be 2-dimensional, got {arr.ndim}D."
            )
        n_samples, n_features = arr.shape
        X = arr

    if not allow_empty and (n_samples == 0 or n_features == 0):
        raise DataValidationError(
            f"Feature matrix 'X' cannot be empty (shape=({n_samples}, {n_features}))."
        )

    if y is None:
        return X, None

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise DataValidationError(
                f"Target 'y' DataFrame must have exactly 1 column, got {y.shape[1]}."
            )
        y_out: np.ndarray | pd.Series = y.iloc[:, 0]
    elif isinstance(y, pd.Series):
        y_out = y
    else:
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            raise DataValidationError(
                f"Target 'y' must be 1-dimensional, got {y_arr.ndim}D."
            )
        y_out = y_arr

    if len(y_out) != n_samples:
        raise DataValidationError(
            f"Mismatched sample counts: X has {n_samples} rows, "
            f"but y has {len(y_out)} elements."
        )

    return X, y_out


def infer_task_type(
    y: Any,
    *,
    model: Any | None = None,
    task: str | None = None,
    classification_cardinality_threshold: int = 20,
) -> TaskType:
    """Infer whether an ML problem is ``'classification'`` or ``'regression'``.

    Explicit ``task`` takes precedence, followed by scikit-learn estimator tags
    (``is_classifier`` / ``is_regressor``), and finally target dtype and
    cardinality heuristics.
    """
    if task is not None:
        normalized = task.strip().lower()
        if normalized not in ("classification", "regression"):
            raise ConfigurationError(
                f"Unsupported task '{task}'. Expected 'classification' or 'regression'."
            )
        return normalized  # type: ignore[return-value]

    if model is not None:
        if is_classifier(model):
            return "classification"
        if is_regressor(model):
            return "regression"

    series = y if isinstance(y, pd.Series) else pd.Series(np.asarray(y))
    non_null = series.dropna()
    if len(non_null) == 0:
        raise DataValidationError("Target 'y' contains only missing values.")

    if pd.api.types.is_bool_dtype(non_null.dtype) or isinstance(
        non_null.dtype, pd.CategoricalDtype
    ):
        return "classification"

    if pd.api.types.is_string_dtype(non_null.dtype) or non_null.dtype == object:
        return "classification"

    if pd.api.types.is_integer_dtype(non_null.dtype):
        if non_null.nunique() <= classification_cardinality_threshold:
            return "classification"
        return "regression"

    if pd.api.types.is_float_dtype(non_null.dtype):
        # Float targets representing discrete classes (e.g. 0.0 / 1.0)
        unique_vals = non_null.unique()
        if len(unique_vals) <= 2 and np.all(np.mod(unique_vals, 1) == 0):
            return "classification"
        return "regression"

    return "classification"


def validate_models_dict(models: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a mapping of model display names to estimator objects."""
    if not isinstance(models, Mapping) or len(models) == 0:
        raise ConfigurationError(
            "'models' must be a non-empty mapping of {name: estimator}."
        )
    validated: dict[str, Any] = {}
    for name, estimator in models.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("Every model name in 'models' must be a non-empty string.")
        if not hasattr(estimator, "predict"):
            raise ModelEvaluationError(
                f"Model '{name}' does not implement a 'predict' method."
            )
        validated[name] = estimator
    return validated


@overload
def to_serializable(value: Mapping[Any, Any]) -> dict[str, Any]: ...


@overload
def to_serializable(value: Any) -> Any: ...


def to_serializable(value: Any) -> Any:
    """Recursively convert numpy/pandas objects into JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return None if (np.isnan(fval) or np.isinf(fval)) else fval
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [to_serializable(item) for item in value.tolist()]
    if isinstance(value, pd.Series):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        return [
            {str(k): to_serializable(v) for k, v in row.items()}
            for row in value.to_dict(orient="records")
        ]
    if isinstance(value, Mapping):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return to_serializable(value.to_dict())
    return str(value)
