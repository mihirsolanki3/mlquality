"""Dataset Quality Toolkit: unified simple and advanced APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from mlquality.data.duplicates import DuplicateDetector, DuplicateResult, detect_duplicates
from mlquality.data.leakage import LeakageChecker, LeakageRiskResult, check_leakage_risks
from mlquality.data.missing_values import (
    MissingValueAnalyzer,
    MissingValueResult,
    analyze_missing_values,
)
from mlquality.data.outliers import (
    OutlierDetector,
    OutlierMethod,
    OutlierResult,
    detect_outliers,
)
from mlquality.data.profiler import (
    CorrelationResult,
    DatasetProfileResult,
    DatasetProfiler,
    TargetAnalysisResult,
    profile_dataset,
)
from mlquality.data.quality_score import QualityScoreResult, compute_quality_score
from mlquality.data.validation import (
    DataTypeValidationResult,
    DataTypeValidator,
    validate_data_types,
)
from mlquality.utils.results import BaseResult
from mlquality.utils.validators import ensure_dataframe, to_serializable


@dataclass
class DataQualityConfig:
    """Configuration options for :class:`DataQuality` analysis."""

    missing_warn_threshold: float = 0.05
    missing_critical_threshold: float = 0.30
    duplicate_subset: Sequence[str] | None = None
    duplicate_keep: Literal["first", "last"] | bool = "first"
    outlier_method: OutlierMethod = "iqr"
    outlier_threshold: float | None = None
    expected_schema: Mapping[str, str] | None = None
    check_consistency: bool = True
    correlation_method: Literal["pearson", "spearman"] = "pearson"
    correlation_threshold: float = 0.85
    imbalance_ratio_threshold: float = 3.0
    leakage_correlation_threshold: float = 0.95
    leakage_purity_threshold: float = 0.98
    id_uniqueness_threshold: float = 0.98


@dataclass
class DataQualityReport(BaseResult):
    """Comprehensive structured dataset quality report."""

    profile_result: DatasetProfileResult
    missing_values_result: MissingValueResult
    duplicates_result: DuplicateResult
    outliers_result: OutlierResult
    validation_result: DataTypeValidationResult
    leakage_result: LeakageRiskResult
    quality_score_result: QualityScoreResult
    dataset_ref: pd.DataFrame | None = field(default=None, repr=False)

    def missing_values(self) -> MissingValueResult:
        """Return structured missing-value analysis results."""
        return self.missing_values_result

    def duplicates(self) -> DuplicateResult:
        """Return structured duplicate-row analysis results."""
        return self.duplicates_result

    def outliers(self) -> OutlierResult:
        """Return structured statistical outlier analysis results."""
        return self.outliers_result

    def validate_types(self) -> DataTypeValidationResult:
        """Return structured data type and consistency validation results."""
        return self.validation_result

    def profile(self) -> DatasetProfileResult:
        """Return dataset profile and column statistics."""
        return self.profile_result

    def correlations(self) -> CorrelationResult:
        """Return numeric feature correlation analysis."""
        return self.profile_result.correlations

    def target_analysis(self) -> TargetAnalysisResult | None:
        """Return target variable distribution analysis if target was supplied."""
        return self.profile_result.target_analysis

    def leakage_risks(self) -> LeakageRiskResult:
        """Return heuristic leakage screening results."""
        return self.leakage_result

    def quality_score(self) -> QualityScoreResult:
        """Return overall quality score breakdown."""
        return self.quality_score_result

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete data quality report to a dictionary."""
        return to_serializable(
            {
                "quality_score": self.quality_score_result.to_dict(),
                "dataset_profile": self.profile_result.to_dict(),
                "missing_values": self.missing_values_result.to_dict(),
                "duplicates": self.duplicates_result.to_dict(),
                "outliers": self.outliers_result.to_dict(),
                "type_validation": self.validation_result.to_dict(),
                "leakage_risks": self.leakage_result.to_dict(),
            }
        )

    def to_markdown(self) -> str:
        """Render the report as a Markdown document."""
        from mlquality.reporting.data_report import render_data_report

        return str(render_data_report(self, format="markdown"))

    def to_html(self, *, include_plots: bool = True) -> str:
        """Render the report as a self-contained HTML document."""
        from mlquality.reporting.data_report import render_data_report

        return str(
            render_data_report(self, format="html", include_plots=include_plots)
        )

    def to_pdf(self, output_path: str | Path, *, include_plots: bool = True) -> Path:
        """Export the report to a PDF file and return its path."""
        from mlquality.reporting.data_report import render_data_report

        result = render_data_report(
            self,
            format="pdf",
            output_path=output_path,
            include_plots=include_plots,
        )
        return Path(result)

    def save_report(
        self,
        output_path: str | Path,
        *,
        format: Literal["html", "json", "markdown", "pdf"] | None = None,
        include_plots: bool = True,
    ) -> Path:
        """Save the dataset quality report to ``output_path``."""
        from mlquality.reporting.data_report import save_data_report

        return save_data_report(
            self,
            output_path,
            format=format,
            include_plots=include_plots,
        )

    def generate_report(
        self,
        output_path: str | Path | None = None,
        *,
        format: Literal["html", "json", "markdown", "pdf"] = "html",
        include_plots: bool = True,
    ) -> str | Path:
        """Generate a formatted report string or save directly to ``output_path``."""
        if output_path is not None:
            return self.save_report(
                output_path,
                format=format,
                include_plots=include_plots,
            )
        from mlquality.reporting.data_report import render_data_report

        return render_data_report(
            self,
            format=format,
            include_plots=include_plots,
        )

    def summary(self) -> str:
        """Format the complete dataset quality report as readable text."""
        sections = [
            "========== DATA QUALITY REPORT ==========",
            self.profile_result.summary(),
            "",
            self.missing_values_result.summary(),
            "",
            self.duplicates_result.summary(),
            "",
            self.outliers_result.summary(),
            "",
            self.validation_result.summary(),
            "",
            self.profile_result.correlations.summary(),
        ]
        if self.leakage_result.target_column is not None:
            sections.extend(["", self.leakage_result.summary()])
        sections.extend(
            [
                "",
                self.quality_score_result.summary(),
                "==========================================",
            ]
        )
        return "\n".join(sections)


class DataQuality:
    """High-level entry point for pre-training dataset quality diagnostics."""

    def __init__(self, config: DataQualityConfig | None = None) -> None:
        self.config = config or DataQualityConfig()

    def analyze(
        self,
        data: pd.DataFrame,
        *,
        target: str | None = None,
        task: str | None = None,
        expected_schema: Mapping[str, str] | None = None,
    ) -> DataQualityReport:
        """Run all dataset quality checks on ``data`` without modifying it."""
        df = ensure_dataframe(data)
        cfg = self.config
        schema = expected_schema if expected_schema is not None else cfg.expected_schema

        profile_res = DatasetProfiler(
            correlation_method=cfg.correlation_method,
            correlation_threshold=cfg.correlation_threshold,
            imbalance_ratio_threshold=cfg.imbalance_ratio_threshold,
        ).profile(df, target=target, task=task)

        missing_res = MissingValueAnalyzer(
            warn_threshold=cfg.missing_warn_threshold,
            critical_threshold=cfg.missing_critical_threshold,
        ).analyze(df)

        dup_res = DuplicateDetector(
            subset=cfg.duplicate_subset,
            keep=cfg.duplicate_keep,
        ).detect(df)

        outlier_cols = [c for c in profile_res.numeric_columns if c != target]
        outlier_res = OutlierDetector(
            method=cfg.outlier_method,
            threshold=cfg.outlier_threshold,
        ).detect(df, columns=outlier_cols if outlier_cols else None)

        validation_res = DataTypeValidator(
            expected_schema=schema,
            check_consistency=cfg.check_consistency,
        ).validate(df)

        leakage_res = LeakageChecker(
            correlation_threshold=cfg.leakage_correlation_threshold,
            categorical_purity_threshold=cfg.leakage_purity_threshold,
            id_uniqueness_threshold=cfg.id_uniqueness_threshold,
        ).check(df, target=target)

        score_res = compute_quality_score(
            missing_values=missing_res,
            duplicates=dup_res,
            outliers=outlier_res,
            validation=validation_res,
            leakage=leakage_res if target is not None else None,
        )

        return DataQualityReport(
            profile_result=profile_res,
            missing_values_result=missing_res,
            duplicates_result=dup_res,
            outliers_result=outlier_res,
            validation_result=validation_res,
            leakage_result=leakage_res,
            quality_score_result=score_res,
            dataset_ref=df,
        )


__all__ = [
    "CorrelationResult",
    "DataQuality",
    "DataQualityConfig",
    "DataQualityReport",
    "DataTypeValidationResult",
    "DataTypeValidator",
    "DatasetProfileResult",
    "DatasetProfiler",
    "DuplicateDetector",
    "DuplicateResult",
    "LeakageChecker",
    "LeakageRiskResult",
    "MissingValueAnalyzer",
    "MissingValueResult",
    "OutlierDetector",
    "OutlierResult",
    "QualityScoreResult",
    "TargetAnalysisResult",
    "analyze_missing_values",
    "check_leakage_risks",
    "compute_quality_score",
    "detect_duplicates",
    "detect_outliers",
    "profile_dataset",
    "validate_data_types",
]
