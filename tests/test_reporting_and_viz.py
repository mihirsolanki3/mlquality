"""Integration tests for visualization and HTML/JSON/Markdown/PDF reporting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.datasets import make_classification  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from mlquality import DataQuality, ModelComparison, ModelEvaluator  # noqa: E402
from mlquality.visualization import (  # noqa: E402
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_missing_values,
    plot_model_comparison,
    plot_outliers,
    plot_roc_curve,
    plot_target_distribution,
    plot_threshold_curve,
)


class TestReportingAndVisualization(unittest.TestCase):
    def test_end_to_end_data_and_model_reports_all_formats(self) -> None:
        rng = np.random.default_rng(42)
        df = pd.DataFrame(
            {
                "age": [25, 32, np.nan, 45, 29, 38, 52, 41, 120, 33] * 10,
                "balance": rng.normal(1500, 400, size=100),
                "duration": rng.normal(200, 60, size=100),
                "job": ["admin", "tech", "services", "admin", "blue-collar"] * 20,
                "subscribed": ([0, 1] * 50),
            }
        )

        data_report = DataQuality().analyze(df, target="subscribed")

        X, y = make_classification(
            n_samples=140, n_features=6, n_informative=4, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        lr = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        eval_result = ModelEvaluator().evaluate(
            lr, X_te, y_te, X_train=X_tr, y_train=y_tr
        )
        comp_result = ModelComparison(
            {
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Random Forest": RandomForestClassifier(n_estimators=15, random_state=42),
            }
        ).compare(X_tr, y_tr, scoring="f1", cv=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            for fmt, ext in [
                ("html", "html"),
                ("json", "json"),
                ("markdown", "md"),
                ("pdf", "pdf"),
            ]:
                data_path = tmp / f"data_report.{ext}"
                model_path = tmp / f"model_report.{ext}"
                comp_path = tmp / f"comp_report.{ext}"

                data_report.save_report(data_path, format=fmt)  # type: ignore[arg-type]
                eval_result.save_report(model_path, format=fmt)  # type: ignore[arg-type]
                comp_result.save_report(comp_path, format=fmt)  # type: ignore[arg-type]

                self.assertTrue(data_path.exists() and data_path.stat().st_size > 100)
                self.assertTrue(model_path.exists() and model_path.stat().st_size > 100)
                self.assertTrue(comp_path.exists() and comp_path.stat().st_size > 100)

            parsed = json.loads((tmp / "data_report.json").read_text(encoding="utf-8"))
            self.assertIn("quality_score", parsed)
            html_content = (tmp / "model_report.html").read_text(encoding="utf-8")
            self.assertIn("<html", html_content)
            md_content = (tmp / "comp_report.md").read_text(encoding="utf-8")
            self.assertIn("# MLQuality", md_content)
            self.assertTrue((tmp / "data_report.pdf").read_bytes().startswith(b"%PDF"))

        # Smoke test all visualization functions cleanly
        figs = [
            plot_missing_values(data_report.missing_values()),
            plot_outliers(df, data_report.outliers()),
            plot_correlation_heatmap(data_report.correlations()),
            plot_target_distribution(data_report.target_analysis()),  # type: ignore[arg-type]
            plot_confusion_matrix(eval_result.confusion_matrix()),
            plot_roc_curve(eval_result.roc_auc()),
            plot_threshold_curve(eval_result.threshold_analysis()),
            plot_model_comparison(comp_result),
        ]
        for fig in figs:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
