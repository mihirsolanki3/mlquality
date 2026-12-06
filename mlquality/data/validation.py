"""Data type validation and category/value consistency checks."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mlquality.utils.exceptions import ConfigurationError
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import ensure_dataframe, to_serializable


@dataclass(frozen=True)
class ValidationIssue:
    """A single data type or consistency finding on a dataset column."""

    column: str
    dtype: str
    issue_type: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert validation issue into a dictionary."""
        return {
            "column": self.column,
            "dtype": self.dtype,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class DataTypeValidationResult(BaseResult):
    """Structured result from data type validation and consistency checks."""

    total_columns: int
    columns_requiring_attention: int
    column_dtypes: dict[str, str]
    issues: list[ValidationIssue]

    @property
    def is_valid(self) -> bool:
        """Return True if no error-level schema mismatches were found."""
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dataframe(self) -> pd.DataFrame:
        """Return validation issues as a DataFrame."""
        if not self.issues:
            return pd.DataFrame(
                columns=["column", "dtype", "issue_type", "severity", "message"]
            )
        return pd.DataFrame(
            [
                {
                    "column": issue.column,
                    "dtype": issue.dtype,
                    "issue_type": issue.issue_type,
                    "severity": issue.severity,
                    "message": issue.message,
                }
                for issue in self.issues
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert validation result into a serializable dictionary."""
        return to_serializable(
            {
                "total_columns": self.total_columns,
                "columns_requiring_attention": self.columns_requiring_attention,
                "is_valid": self.is_valid,
                "column_dtypes": self.column_dtypes,
                "issues": [issue.to_dict() for issue in self.issues],
            }
        )

    def summary(self) -> str:
        """Return a concise human-readable data type validation summary."""
        lines = [
            "Data Type Validation",
            "--------------------",
            f"{self.columns_requiring_attention} columns require attention",
        ]
        if not self.issues:
            lines.append("All inspected columns have consistent data types and formats.")
        else:
            for issue in self.issues:
                lines.append(
                    f"  [{issue.severity.upper()}] {issue.column} ({issue.dtype}): {issue.message}"
                )
        return "\n".join(lines)


class DataTypeValidator:
    """Validate column data types, schema expectations, and value consistency."""

    _BOOLEAN_TOKENS = {"true", "false", "yes", "no", "y", "n", "0", "1"}

    def __init__(
        self,
        *,
        expected_schema: Mapping[str, str] | None = None,
        check_consistency: bool = True,
        high_cardinality_ratio: float = 0.9,
        sample_size: int = 2000,
    ) -> None:
        if expected_schema is not None and not isinstance(expected_schema, Mapping):
            raise ConfigurationError("'expected_schema' must be a mapping of {column: dtype}.")
        if not (0.0 < high_cardinality_ratio <= 1.0):
            raise ConfigurationError("'high_cardinality_ratio' must be in (0.0, 1.0].")
        if sample_size <= 0:
            raise ConfigurationError("'sample_size' must be positive.")

        self.expected_schema = dict(expected_schema) if expected_schema is not None else None
        self.check_consistency = check_consistency
        self.high_cardinality_ratio = high_cardinality_ratio
        self.sample_size = sample_size

    @staticmethod
    def _dtype_matches(actual_dtype: Any, expected: str) -> bool:
        actual_str = str(actual_dtype).lower()
        exp = expected.strip().lower()
        if exp in actual_str:
            return True
        aliases: dict[str, tuple[str, ...]] = {
            "numeric": ("int", "float", "uint"),
            "number": ("int", "float", "uint"),
            "int": ("int", "uint"),
            "integer": ("int", "uint"),
            "float": ("float",),
            "string": ("object", "str", "string"),
            "str": ("object", "str", "string"),
            "category": ("category",),
            "categorical": ("category", "object", "str", "string"),
            "bool": ("bool",),
            "boolean": ("bool",),
            "datetime": ("datetime",),
        }
        tokens = aliases.get(exp, (exp,))
        return any(tok in actual_str for tok in tokens)

    def _inspect_string_like_column(
        self, col: str, series: pd.Series, dtype_str: str
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        non_null = series.dropna()
        if len(non_null) == 0:
            return issues

        sample = non_null.iloc[: self.sample_size]

        # 1. Mixed Python types inside an object column
        if series.dtype == object:
            py_types = {type(v).__name__ for v in sample}
            if len(py_types) > 1:
                issues.append(
                    ValidationIssue(
                        column=col,
                        dtype=dtype_str,
                        issue_type="mixed_types",
                        severity="warning",
                        message=f"Contains mixed Python types: {sorted(py_types)}.",
                        details={"python_types": sorted(py_types)},
                    )
                )

        str_vals = sample.astype(str)
        stripped = str_vals.str.strip()

        # 2. Numeric-like strings (e.g. "123", "45.6", "$1,200")
        cleaned_num = stripped.str.replace(r"[,$]", "", regex=True)
        parsed_num = pd.to_numeric(cleaned_num, errors="coerce")
        numeric_ratio = float(parsed_num.notna().mean())
        if numeric_ratio >= 0.9:
            issues.append(
                ValidationIssue(
                    column=col,
                    dtype=dtype_str,
                    issue_type="numeric_as_string",
                    severity="warning",
                    message=(
                        f"{numeric_ratio * 100:.1f}% of sampled values look numeric "
                        "but are stored as text."
                    ),
                    details={"numeric_parse_ratio": round(numeric_ratio, 4)},
                )
            )
            return issues

        # 3. Boolean-like strings
        lower_tokens = set(stripped.str.lower().unique())
        if lower_tokens and lower_tokens.issubset(self._BOOLEAN_TOKENS) and len(lower_tokens) <= 2:
            issues.append(
                ValidationIssue(
                    column=col,
                    dtype=dtype_str,
                    issue_type="boolean_as_string",
                    severity="info",
                    message="Contains boolean-like string tokens; consider boolean dtype.",
                    details={"observed_tokens": sorted(lower_tokens)},
                )
            )

        # 4. Datetime-like strings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed_dt = pd.to_datetime(stripped, errors="coerce")
        dt_ratio = float(parsed_dt.notna().mean())
        if dt_ratio >= 0.9:
            issues.append(
                ValidationIssue(
                    column=col,
                    dtype=dtype_str,
                    issue_type="datetime_as_string",
                    severity="warning",
                    message=(
                        f"{dt_ratio * 100:.1f}% of sampled values parse as datetimes "
                        "but are stored as text."
                    ),
                    details={"datetime_parse_ratio": round(dt_ratio, 4)},
                )
            )

        # 5. Category consistency: whitespace or case variants
        if self.check_consistency:
            raw_unique = set(str_vals.unique())
            norm_groups: dict[str, set[str]] = {}
            for val in raw_unique:
                norm = val.strip().lower()
                norm_groups.setdefault(norm, set()).add(val)
            inconsistent = {
                k: sorted(v) for k, v in norm_groups.items() if len(v) > 1
            }
            if inconsistent:
                sample_variants = dict(list(inconsistent.items())[:5])
                issues.append(
                    ValidationIssue(
                        column=col,
                        dtype=dtype_str,
                        issue_type="inconsistent_categories",
                        severity="warning",
                        message=(
                            f"Found {len(inconsistent)} category groups with casing or "
                            "whitespace inconsistencies."
                        ),
                        details={"examples": sample_variants},
                    )
                )

            # High-cardinality text/ID check
            n_unique = int(non_null.nunique())
            if len(non_null) >= 20 and (n_unique / len(non_null)) >= self.high_cardinality_ratio:
                issues.append(
                    ValidationIssue(
                        column=col,
                        dtype=dtype_str,
                        issue_type="high_cardinality",
                        severity="info",
                        message=(
                            f"High cardinality ({n_unique}/{len(non_null)} unique values); "
                            "possible identifier or free-text field."
                        ),
                        details={"unique_count": n_unique, "non_null_count": int(len(non_null))},
                    )
                )

        return issues

    def validate(self, data: pd.DataFrame) -> DataTypeValidationResult:
        """Validate data types and consistency rules on ``data``."""
        df = ensure_dataframe(data)
        issues: list[ValidationIssue] = []
        column_dtypes = {str(col): str(df[col].dtype) for col in df.columns}

        # Schema check if provided
        if self.expected_schema is not None:
            for col_name, expected_type in self.expected_schema.items():
                if col_name not in df.columns:
                    issues.append(
                        ValidationIssue(
                            column=col_name,
                            dtype="missing",
                            issue_type="missing_expected_column",
                            severity="error",
                            message=f"Expected column '{col_name}' ({expected_type}) is missing.",
                            details={"expected_dtype": expected_type},
                        )
                    )
                    continue
                actual_dtype = df[col_name].dtype
                if not self._dtype_matches(actual_dtype, expected_type):
                    issues.append(
                        ValidationIssue(
                            column=col_name,
                            dtype=str(actual_dtype),
                            issue_type="schema_dtype_mismatch",
                            severity="error",
                            message=(
                                f"Expected dtype compatible with '{expected_type}', "
                                f"got '{actual_dtype}'."
                            ),
                            details={
                                "expected_dtype": expected_type,
                                "actual_dtype": str(actual_dtype),
                            },
                        )
                    )

        for col in df.columns:
            col_name = str(col)
            series = df[col]
            dtype_str = str(series.dtype)
            non_null = series.dropna()

            if len(non_null) == 0:
                issues.append(
                    ValidationIssue(
                        column=col_name,
                        dtype=dtype_str,
                        issue_type="all_missing",
                        severity="warning",
                        message="Column contains only missing values.",
                    )
                )
                continue

            if self.check_consistency and non_null.nunique(dropna=True) <= 1:
                issues.append(
                    ValidationIssue(
                        column=col_name,
                        dtype=dtype_str,
                        issue_type="constant_column",
                        severity="info",
                        message="Column has only a single unique non-null value (zero variance).",
                    )
                )

            if (
                series.dtype == object
                or pd.api.types.is_string_dtype(series.dtype)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                issues.extend(self._inspect_string_like_column(col_name, series, dtype_str))

        affected_cols = {issue.column for issue in issues}
        return DataTypeValidationResult(
            total_columns=int(df.shape[1]),
            columns_requiring_attention=len(affected_cols),
            column_dtypes=column_dtypes,
            issues=issues,
        )


def validate_data_types(
    data: pd.DataFrame,
    *,
    expected_schema: Mapping[str, str] | None = None,
    check_consistency: bool = True,
    high_cardinality_ratio: float = 0.9,
) -> DataTypeValidationResult:
    """Validate column data types and value consistency."""
    return DataTypeValidator(
        expected_schema=expected_schema,
        check_consistency=check_consistency,
        high_cardinality_ratio=high_cardinality_ratio,
    ).validate(data)
