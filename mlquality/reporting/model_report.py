"""Model evaluation and comparison report rendering across HTML, JSON, Markdown, and PDF."""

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
    from mlquality.evaluation import ComparisonResult, EvaluationResult


def _build_evaluation_sections(
    result: EvaluationResult,
    *,
    include_plots: bool,
) -> tuple[str, str, list[tuple[str, str]], list[ReportSection], list[Any]]:
    title = f"MLQuality — Model Evaluation Report ({result.model_name})"
    subtitle = f"Task: {result.task.title()} | Samples: {result.n_samples:,}"

    plot_uris: dict[str, str] = {}
    pdf_figures: list[Any] = []
    if include_plots:
        try:
            from mlquality.visualization._helpers import figure_to_base64
            from mlquality.visualization.model_plots import (
                plot_confusion_matrix,
                plot_residuals,
                plot_roc_curve,
                plot_threshold_curve,
            )

            if result.confusion_matrix_result is not None:
                pdf_figures.append(plot_confusion_matrix(result.confusion_matrix_result))
                plot_uris["cm"] = figure_to_base64(
                    plot_confusion_matrix(result.confusion_matrix_result)
                )
            if result.roc_auc_result is not None and result.roc_auc_result.available:
                pdf_figures.append(plot_roc_curve(result.roc_auc_result))
                plot_uris["roc"] = figure_to_base64(
                    plot_roc_curve(result.roc_auc_result)
                )
            if result.threshold_result is not None:
                pdf_figures.append(plot_threshold_curve(result.threshold_result))
                plot_uris["threshold"] = figure_to_base64(
                    plot_threshold_curve(result.threshold_result)
                )
            if result.regression_result is not None and result.y_pred is not None:
                pdf_figures.append(plot_residuals(result))
                plot_uris["residuals"] = figure_to_base64(plot_residuals(result))
        except ReportingError:
            pass

    sections: list[ReportSection] = []
    kpis: list[tuple[str, str]] = [
        ("Model", result.model_name),
        ("Task", result.task.title()),
        ("Samples", f"{result.n_samples:,}"),
    ]

    if result.task == "classification" and result.classification_result is not None:
        cls_res = result.classification_result
        kpis.extend(
            [
                ("Accuracy", f"{cls_res.accuracy:.4f}"),
                ("F1-Score", f"{cls_res.f1:.4f}"),
            ]
        )
        if cls_res.roc_auc is not None:
            kpis.append(("ROC-AUC", f"{cls_res.roc_auc:.4f}"))

        per_class_df = cls_res.to_dataframe()
        sections.append(
            ReportSection(
                title="Classification Metrics",
                summary_items=[
                    ("Accuracy", f"{cls_res.accuracy:.4f}"),
                    ("Balanced Accuracy", f"{cls_res.balanced_accuracy:.4f}"),
                    ("Precision", f"{cls_res.precision:.4f}"),
                    ("Recall", f"{cls_res.recall:.4f}"),
                    ("F1-Score", f"{cls_res.f1:.4f}"),
                    ("Averaging", cls_res.average),
                ],
                headers=list(per_class_df.columns) if not per_class_df.empty else [],
                rows=[
                    [str(v) for v in row]
                    for row in per_class_df.itertuples(index=False, name=None)
                ],
            )
        )

        if result.confusion_matrix_result is not None:
            cm_df = result.confusion_matrix_result.to_dataframe().reset_index()
            cm_df = cm_df.rename(columns={"index": "Actual \\ Predicted"})
            sections.append(
                ReportSection(
                    title="Confusion Matrix",
                    headers=list(cm_df.columns),
                    rows=[
                        [str(v) for v in row]
                        for row in cm_df.itertuples(index=False, name=None)
                    ],
                    image_data_uris=[plot_uris["cm"]] if "cm" in plot_uris else [],
                )
            )

        if result.roc_auc_result is not None:
            roc = result.roc_auc_result
            roc_items = [("Available", str(roc.available))]
            if roc.available:
                if roc.roc_auc is not None:
                    roc_items.append(("ROC-AUC", f"{roc.roc_auc:.4f}"))
                if roc.score_source:
                    roc_items.append(("Score Source", roc.score_source))
            sections.append(
                ReportSection(
                    title="ROC-AUC Analysis",
                    summary_items=roc_items,
                    notes=[roc.reason] if roc.reason else [],
                    image_data_uris=[plot_uris["roc"]] if "roc" in plot_uris else [],
                )
            )

        if result.threshold_result is not None:
            thr_df = result.threshold_result.to_dataframe()
            sections.append(
                ReportSection(
                    title="Threshold Analysis",
                    summary_items=[
                        ("Positive Label", str(result.threshold_result.pos_label)),
                        ("Best F1 Threshold", f"{result.threshold_result.best_f1_threshold:.2f}"),
                    ],
                    headers=list(thr_df.columns),
                    rows=[
                        [str(v) for v in row]
                        for row in thr_df.itertuples(index=False, name=None)
                    ],
                    image_data_uris=(
                        [plot_uris["threshold"]] if "threshold" in plot_uris else []
                    ),
                )
            )
    elif result.regression_result is not None:
        reg = result.regression_result
        kpis.extend(
            [
                ("RMSE", f"{reg.rmse:.4f}"),
                ("MAE", f"{reg.mae:.4f}"),
                ("R2", f"{reg.r2:.4f}"),
            ]
        )
        sections.append(
            ReportSection(
                title="Regression Metrics",
                summary_items=[
                    ("MAE", f"{reg.mae:.4f}"),
                    ("MSE", f"{reg.mse:.4f}"),
                    ("RMSE", f"{reg.rmse:.4f}"),
                    ("R2", f"{reg.r2:.4f}"),
                    ("Explained Variance", f"{reg.explained_variance:.4f}"),
                    ("Median AE", f"{reg.median_ae:.4f}"),
                    ("Max Error", f"{reg.max_error:.4f}"),
                    ("Residual Mean / Std", f"{reg.residual_mean:.4f} / {reg.residual_std:.4f}"),
                ],
                image_data_uris=(
                    [plot_uris["residuals"]] if "residuals" in plot_uris else []
                ),
            )
        )

    if result.train_test_result is not None:
        tt = result.train_test_result
        sections.append(
            ReportSection(
                title="Train vs Test Generalization",
                headers=["Metric", "Train", "Test", "Gap"],
                rows=[
                    [
                        m,
                        f"{tt.train_metrics[m]:.4f}",
                        f"{tt.test_metrics[m]:.4f}",
                        f"{tt.generalization_gaps[m]:+.4f}",
                    ]
                    for m in tt.train_metrics
                ],
            )
        )

    if result.overfitting_result is not None:
        ov = result.overfitting_result
        sections.append(
            ReportSection(
                title="Overfitting Diagnostics",
                summary_items=[
                    ("Risk Level", ov.risk_level.upper()),
                    ("Primary Metric", ov.primary_metric),
                    ("Generalization Gap", f"{ov.generalization_gap:+.4f}"),
                ],
                notes=ov.indicators + [ov.disclaimer],
            )
        )

    return title, subtitle, kpis, sections, pdf_figures


def _build_comparison_sections(
    result: ComparisonResult,
    *,
    include_plots: bool,
) -> tuple[str, str, list[tuple[str, str]], list[ReportSection], list[Any]]:
    title = "MLQuality — Model Comparison Report"
    subtitle = f"Task: {result.task.title()} | Mode: {result.mode} | Ranked by: {result.scoring}"

    kpis = [
        ("Best Model", result.best_model),
        ("Models Compared", str(len(result.table))),
        ("Ranking Metric", result.scoring),
    ]

    plot_uris: list[str] = []
    pdf_figures: list[Any] = []
    if include_plots:
        try:
            from mlquality.visualization._helpers import figure_to_base64
            from mlquality.visualization.model_plots import plot_model_comparison

            pdf_figures.append(plot_model_comparison(result))
            plot_uris.append(figure_to_base64(plot_model_comparison(result)))
        except ReportingError:
            pass

    df = result.table
    sections = [
        ReportSection(
            title="Model Leaderboard",
            summary_items=[
                ("Top Model", result.best_model),
                ("Evaluation Mode", result.mode),
            ],
            headers=list(df.columns),
            rows=[[str(v) for v in row] for row in df.itertuples(index=False, name=None)],
            notes=result.notes,
            image_data_uris=plot_uris,
        )
    ]
    return title, subtitle, kpis, sections, pdf_figures


def render_model_report(
    result: EvaluationResult | ComparisonResult,
    *,
    format: ReportFormat = "html",
    output_path: str | Path | None = None,
    include_plots: bool = True,
) -> str | Path:
    """Render an :class:`EvaluationResult` or :class:`ComparisonResult`."""
    fmt = resolve_report_format(format, output_path)
    if fmt == "json":
        content = render_json_document(result.to_dict())
        return save_rendered_text(content, Path(output_path)) if output_path else content

    if hasattr(result, "table"):
        title, subtitle, kpis, sections, pdf_figures = _build_comparison_sections(
            result,  # type: ignore[arg-type]
            include_plots=include_plots and fmt in ("html", "pdf"),
        )
    else:
        title, subtitle, kpis, sections, pdf_figures = _build_evaluation_sections(
            result,  # type: ignore[arg-type]
            include_plots=include_plots and fmt in ("html", "pdf"),
        )

    if fmt == "pdf":
        if output_path is None:
            raise ReportingError("'output_path' is required when exporting a PDF report.")
        out_path = Path(output_path)
        write_pdf_report(title, subtitle, result.summary(), pdf_figures, out_path)
        return out_path

    if fmt == "markdown":
        content = render_markdown_document(title, subtitle, sections)
    else:
        content = render_html_document(title, subtitle, kpis, sections)

    return save_rendered_text(content, Path(output_path)) if output_path else content


def save_model_report(
    result: EvaluationResult | ComparisonResult,
    output_path: str | Path,
    *,
    format: ReportFormat | None = None,
    include_plots: bool = True,
) -> Path:
    """Save a model evaluation or comparison report to disk."""
    fmt = resolve_report_format(format, output_path)
    res = render_model_report(
        result,
        format=fmt,
        output_path=output_path,
        include_plots=include_plots,
    )
    return Path(res)
