"""Tests for outlier detection methods and guarantees."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from mlquality.data.outliers import OutlierDetector, detect_outliers
from mlquality.utils.exceptions import ConfigurationError


class TestOutliers(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "balance": [100, 110, 105, 98, 102, 107, 99, 104, 108, 5000],
                "constant": [5.0] * 10,
                "category": ["a"] * 10,
            }
        )

    def test_iqr_zscore_and_modified_zscore(self) -> None:
        iqr_res = detect_outliers(self.df, method="iqr")
        self.assertEqual(iqr_res.method, "iqr")
        self.assertEqual(iqr_res.columns_analyzed, 2)
        by_col = {c.column: c for c in iqr_res.column_details}
        self.assertEqual(by_col["balance"].outlier_count, 1)
        self.assertEqual(by_col["balance"].max_outlier, 5000.0)
        self.assertIn("not automatically classified", iqr_res.note)

        z_res = detect_outliers(self.df, method="zscore", threshold=2.5)
        z_by_col = {c.column: c for c in z_res.column_details}
        self.assertEqual(z_by_col["balance"].outlier_count, 1)

        mad_res = detect_outliers(self.df, method="modified_zscore")
        mad_by_col = {c.column: c for c in mad_res.column_details}
        self.assertEqual(mad_by_col["balance"].outlier_count, 1)
        self.assertEqual(mad_by_col["constant"].outlier_count, 0)

    def test_does_not_mutate_input_and_rejects_bad_config(self) -> None:
        original = self.df.copy()
        _ = detect_outliers(self.df)
        pd.testing.assert_frame_equal(self.df, original)

        with self.assertRaises(ConfigurationError):
            OutlierDetector(method="invalid")  # type: ignore[arg-type]

        with self.assertRaises(ConfigurationError):
            OutlierDetector(method="iqr", threshold=-1.0)

    def test_handles_all_nan_or_short_columns(self) -> None:
        df = pd.DataFrame({"small": [1.0, 2.0, np.nan]})
        res = detect_outliers(df)
        self.assertEqual(res.total_outlier_observations, 0)


if __name__ == "__main__":
    unittest.main()
