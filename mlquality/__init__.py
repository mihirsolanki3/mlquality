"""MLQuality: Professional ML Data Quality & Model Evaluation Toolkit."""

from __future__ import annotations

from mlquality.data import DataQuality, DataQualityConfig, DataQualityReport
from mlquality.evaluation import (
    ComparisonResult,
    EvaluationConfig,
    EvaluationResult,
    ModelComparison,
    ModelEvaluator,
)
from mlquality.utils.exceptions import (
    ConfigurationError,
    DataValidationError,
    MLQualityError,
    ModelEvaluationError,
    ReportingError,
)

__version__ = "0.1.0"

__all__ = [
    "ComparisonResult",
    "ConfigurationError",
    "DataQuality",
    "DataQualityConfig",
    "DataQualityReport",
    "DataValidationError",
    "EvaluationConfig",
    "EvaluationResult",
    "MLQualityError",
    "ModelComparison",
    "ModelEvaluationError",
    "ModelEvaluator",
    "ReportingError",
    "__version__",
]
