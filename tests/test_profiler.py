"""Tests for dataset profiler, correlation analyzer, target analyzer, and DataQuality."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from mlquality.data import DataQuality, DataQualityConfig, profile_dataset


class TestProfilerAndDataQuality(unittest.TestCase):
    def test_profile_dataset_correlations_and_target(self) -> None:
        rng = np.random.default_rng(42)
        x1 = rng.normal(0, 1, size=50)
        x2 = x1 * 2.0 + 0.01  # highly correlated with x1
        df = pd.DataFrame(
            {
                "x1": x1,
                "x2": x2,
                "cat": ["A", "B"] * 25,
                "subscribed": ["no"] * 40 + ["yes"] * 10,
            }
        )
        prof = profile_dataset(df, target="subscribed", correlation_threshold=0.9)
        self.assertEqual(prof.rows, 50)
        self.assertEqual(prof.columns, 4)
        self.assertEqual(len(prof.correlations.high_correlation_pairs), 1)
        self.assertIsNotNone(prof.target_analysis)
        assert prof.target_analysis is not None
        self.assertEqual(prof.target_analysis.task_type, "classification")
        self.assertTrue(prof.target_analysis.is_imbalanced)
        self.assertAlmostEqual(prof.target_analysis.imbalance_ratio or 0.0, 4.0)

    def test_data_quality_simple_and_advanced_api(self) -> None:
        df = pd.DataFrame(
            {
                "age": [25, 30, None, 40, 30, 120, 28, 35, 31, 29],
                "job": ["eng", "doc", "eng", None, "doc", "eng", "art", "doc", "eng", "art"],
                "balance": [100, 200, 150, 300, 250, 100, 180, 220, 210, 190],
                "subscribed": [0, 1, 0, 1, 1, 0, 0, 1, 0, 0],
            }
        )
        # Duplicate one row cleanly
        df = pd.concat([df, df.iloc[[1]]], ignore_index=True)

        quality = DataQuality(DataQualityConfig(outlier_method="iqr"))
        report = quality.analyze(df, target="subscribed")

        self.assertEqual(report.missing_values().total_missing, 2)
        self.assertEqual(report.duplicates().duplicate_count, 1)
        self.assertGreaterEqual(report.quality_score().overall_score, 0.0)
        self.assertLessEqual(report.quality_score().overall_score, 100.0)

        text = report.summary()
        self.assertIn("DATA QUALITY REPORT", text)
        self.assertIn("Missing Values", text)
        self.assertIn("Duplicate Rows", text)
        self.assertIn("Outlier Analysis", text)
        self.assertIn("Data Type Validation", text)

        payload = report.to_dict()
        self.assertIn("quality_score", payload)
        self.assertIn("dataset_profile", payload)


if __name__ == "__main__":
    unittest.main()
