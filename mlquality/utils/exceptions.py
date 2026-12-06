"""Custom exception hierarchy for the mlquality library."""

from __future__ import annotations


class MLQualityError(Exception):
    """Base exception for all mlquality errors."""


class DataValidationError(MLQualityError, ValueError):
    """Raised when an input dataset, target, or feature matrix is invalid."""


class ConfigurationError(MLQualityError, ValueError):
    """Raised when an invalid configuration option or parameter is supplied."""


class ModelEvaluationError(MLQualityError):
    """Raised when model evaluation or comparison cannot be performed."""


class ReportingError(MLQualityError):
    """Raised when report generation or export fails."""
