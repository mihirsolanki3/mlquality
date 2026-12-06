"""Tests for missing value analysis."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from mlquality.data.missing_values import MissingValueAnalyzer, analyze_missing_values
from mlquality.utils.exceptions import ConfigurationError, DataValidationError


class TestMissingValues(unittest.TestCase):
    def test_detects_missing_counts_and_severities(self) -> None:
        df = pd.DataFrame(
            {
                "age": [25.0, np.nan, 40.0, 35.0, 50.0, 29.0, 31.0, 44.0, 38.0, 41.0],
                "job": ["eng", "eng", None, "doc", None, None, None, "eng", "doc", "eng"],
                "city": ["NYC"] * 10,
            }
        )
        res = analyze_missing_values(df, warn_threshold=0.05, critical_threshold=0.30)
        self.assertEqual(res.total_rows, 10)
        self.assertEqual(res.total_columns, 3)
        self.assertEqual(res.total_missing, 5)
        self.assertEqual(res.columns_with_missing, 2)

        by_col = {item.column: item for item in res.column_details}
        self.assertEqual(by_col["job"].missing_count, 4)
        self.assertEqual(by_col["job"].severity, "critical")
        self.assertEqual(by_col["age"].missing_count, 1)
        self.assertEqual(by_col["age"].severity, "warning")
        self.assertEqual(by_col["city"].severity, "none")

        summary_df = res.to_dataframe()
        self.assertEqual(len(summary_df), 3)
        self.assertIn("Missing Values", res.summary())

    def test_subset_columns_and_invalid_thresholds(self) -> None:
        df = pd.DataFrame({"a": [1, None], "b": [1, 2]})
        res = MissingValueAnalyzer().analyze(df, columns=["b"])
        self.assertEqual(res.total_missing, 0)
        self.assertEqual(res.total_columns, 1)

        with self.assertRaises(ConfigurationError):
            MissingValueAnalyzer(warn_threshold=0.5, critical_threshold=0.2)

        with self.assertRaises(DataValidationError):
            analyze_missing_values(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
