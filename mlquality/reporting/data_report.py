"""Dataset quality report rendering across HTML, JSON, Markdown, and PDF."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlquality.reporting._common import (
    ReportFormat,
    ReportSection,
    render_html_document,
    render_json_document,
    render_markdown_document,
    resolve_report_format,
    save_rendered_text,
    write_pdf_report,
)
from mlquality.utils.exceptions import ReportingError

if TYPE_CHECKING:
    from mlquality.data import DataQualityReport


def _build_data_sections(
    report: DataQualityReport,
    *,
    include_plots: bool,
) -> tuple[list[tuple[str, str]], list[ReportSection], list[Any]]:
    prof = report.profile_result
    miss = report.missing_values_result
    dup = report.duplicates_result
    out = report.outliers_result
    val = report.validation_result
    leak = report.leakage_result
    score = report.quality_score_result

    kpis = [
        ("Quality Score", f"{score.overall_score:.1f} / 100 ({score.grade})"),
        ("Rows", f"{prof.rows:,}"),
        ("Columns", f"{prof.columns:,}"),
        ("Missing Cells", f"{miss.overall_missing_percentage:.2f}%"),
        ("Duplicates", f"{dup.duplicate_count:,}"),
    ]

    plot_uris: dict[str, str] = {}
    pdf_figures: list[Any] = []
    if include_plots:
        try:
            from mlquality.visualization._helpers import figure_to_base64
            from mlquality.visualization.data_plots import (
                plot_correlation_heatmap,
                plot_missing_values,
                plot_outliers,
                plot_target_distribution,
            )

            if miss.columns_with_missing > 0:
                fig_m = plot_missing_values(miss)
                pdf_figures.append(fig_m)
                plot_uris["missing"] = figure_to_base64(
                    plot_missing_values(miss)
                )
            if report.dataset_ref is not None and out.columns_analyzed > 0:
                fig_o = plot_outliers(report.dataset_ref, out)
                pdf_figures.append(fig_o)
                plot_uris["outliers"] = figure_to_base64(
                    plot_outliers(report.dataset_ref, out)
                )
            if not prof.correlations.correlation_matrix.empty:
                fig_c = plot_correlation_heatmap(prof.correlations)
                pdf_figures.append(fig_c)
                plot_uris["correlations"] = figure_to_base64(
                    plot_correlation_heatmap(prof.correlations)
                )
            if prof.target_analysis is not None and prof.target_analysis.class_counts:
                fig_t = plot_target_distribution(prof.target_analysis)
                pdf_figures.append(fig_t)
                plot_uris["target"] = figure_to_base64(
                    plot_target_distribution(prof.target_analysis)
                )
        except ReportingError:
            pass

    sections: list[ReportSection] = [
        ReportSection(
            title="Dataset Overview & Quality Score",
            summary_items=[
                ("Rows", f"{prof.rows:,}"),
                ("Columns", f"{prof.columns:,}"),
                ("Memory Usage", f"{prof.memory_mb:.2f} MB"),
                ("Overall Score", f"{score.overall_score:.1f} / 100 (Grade {score.grade})"),
            ],
            notes=score.deductions,
        ),
        ReportSection(
            title="Missing Values",
            summary_items=[
                ("Total Missing Cells", f"{miss.total_missing:,} ({miss.overall_missing_percentage:.2f}%)"),
                ("Affected Columns", f"{miss.columns_with_missing} / {miss.total_columns}"),
            ],
            headers=["Column", "Missing Count", "Missing %", "Dtype", "Severity"],
            rows=[
                [
                    c.column,
                    str(c.missing_count),
                    f"{c.missing_percentage:.2f}%",
                    c.dtype,
                    c.severity,
                ]
                for c in miss.missing_columns()
            ],
            image_data_uris=[plot_uris["missing"]] if "missing" in plot_uris else [],
        ),
        ReportSection(
            title="Duplicate Rows",
            summary_items=[
                ("Duplicate Rows", f"{dup.duplicate_count:,} ({dup.duplicate_percentage:.2f}%)"),
                ("Unique Rows", f"{dup.unique_row_count:,}"),
                ("Duplicate Groups", f"{dup.exact_duplicate_groups:,}"),
            ],
        ),
        ReportSection(
            title="Outlier Analysis",
            summary_items=[
                ("Method", out.method),
                ("Threshold", str(out.threshold)),
                ("Numeric Columns Analyzed", str(out.columns_analyzed)),
                ("Potential Outlier Observations", f"{out.total_outlier_observations:,}"),
            ],
            headers=["Column", "Outliers", "Outlier %", "Lower Bound", "Upper Bound"],
            rows=[
                [
                    c.column,
                    str(c.outlier_count),
                    f"{c.outlier_percentage:.2f}%",
                    str(c.lower_bound),
                    str(c.upper_bound),
                ]
                for c in out.columns_with_outliers()
            ],
            notes=[out.note],
            image_data_uris=[plot_uris["outliers"]] if "outliers" in plot_uris else [],
        ),
        ReportSection(
            title="Data Type & Consistency Validation",
            summary_items=[
                ("Columns Inspected", str(val.total_columns)),
                ("Columns Requiring Attention", str(val.columns_requiring_attention)),
            ],
            headers=["Column", "Dtype", "Issue Type", "Severity", "Message"],
            rows=[
                [i.column, i.dtype, i.issue_type, i.severity, i.message]
                for i in val.issues
            ],
        ),
        ReportSection(
            title="Correlation Analysis",
            summary_items=[
                ("Method", prof.correlations.method),
                ("Threshold", f"|r| >= {prof.correlations.threshold}"),
                ("High-Correlation Pairs", str(len(prof.correlations.high_correlation_pairs))),
            ],
            headers=["Feature 1", "Feature 2", "Correlation"],
            rows=[
                [p.feature_1, p.feature_2, f"{p.correlation:.4f}"]
                for p in prof.correlations.high_correlation_pairs
            ],
            image_data_uris=[plot_uris["correlations"]] if "correlations" in plot_uris else [],
        ),
    ]

    if prof.target_analysis is not None:
        ta = prof.target_analysis
        target_rows = [
            [cls, str(cnt), f"{ta.class_percentages.get(cls, 0.0):.2f}%"]
            for cls, cnt in ta.class_counts.items()
        ]
        sections.append(
            ReportSection(
                title=f"Target Analysis ({ta.target_column})",
                summary_items=[
                    ("Inferred Task", ta.task_type),
                    ("Missing Target Values", str(ta.missing_count)),
                    ("Unique Values", str(ta.unique_count)),
                ],
                headers=["Class", "Count", "Percentage"] if target_rows else [],
                rows=target_rows,
                image_data_uris=[plot_uris["target"]] if "target" in plot_uris else [],
            )
        )

    if leak.target_column is not None:
        sections.append(
            ReportSection(
                title="Leakage Risk Screening",
                summary_items=[
                    ("Target Column", leak.target_column),
                    ("Features Checked", str(leak.features_checked)),
                    ("Warnings", str(len(leak.warnings))),
                ],
                headers=["Column", "Risk Type", "Severity", "Message"],
                rows=[
                    [w.column, w.risk_type, w.severity, w.message]
                    for w in leak.warnings
                ],
                notes=[leak.disclaimer],
            )
        )

    return kpis, sections, pdf_figures


def render_data_report(
    report: DataQualityReport,
    *,
    format: ReportFormat = "html",
    output_path: str | Path | None = None,
    include_plots: bool = True,
) -> str | Path:
    """Render a :class:`DataQualityReport` in HTML, JSON, Markdown, or PDF."""
    fmt = resolve_report_format(format, output_path)
    if fmt == "json":
        content = render_json_document(report.to_dict())
        return save_rendered_text(content, Path(output_path)) if output_path else content

    title = "MLQuality — Dataset Quality Report"
    subtitle = f"Rows: {report.profile_result.rows:,} | Columns: {report.profile_result.columns:,}"

    if fmt == "pdf":
        if output_path is None:
            raise ReportingError("'output_path' is required when exporting a PDF report.")
        _, _, pdf_figures = _build_data_sections(report, include_plots=include_plots)
        out_path = Path(output_path)
        write_pdf_report(title, subtitle, report.summary(), pdf_figures, out_path)
        return out_path

    kpis, sections, _ = _build_data_sections(
        report, include_plots=(include_plots and fmt == "html")
    )
    if fmt == "markdown":
        content = render_markdown_document(title, subtitle, sections)
    else:
        content = render_html_document(title, subtitle, kpis, sections)

    return save_rendered_text(content, Path(output_path)) if output_path else content


def save_data_report(
    report: DataQualityReport,
    output_path: str | Path,
    *,
    format: ReportFormat | None = None,
    include_plots: bool = True,
) -> Path:
    """Save a dataset quality report to disk, inferring format from extension if omitted."""
    fmt = resolve_report_format(format, output_path)
    res = render_data_report(
        report,
        format=fmt,
        output_path=output_path,
        include_plots=include_plots,
    )
    return Path(res)
