"""Tests for leakage screening and composite data quality score."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from mlquality.data import DataQuality
from mlquality.data.leakage import check_leakage_risks


class TestLeakageAndScore(unittest.TestCase):
    def test_detects_leakage_heuristics_with_disclaimer(self) -> None:
        n = 60
        y = np.array([0, 1] * (n // 2))
        df = pd.DataFrame(
            {
                "feature_clean": np.linspace(0, 1, n),
                "future_outcome": y.astype(float) * 10.0,
                "leak_exact": y,
                "target": y,
            }
        )
        res = check_leakage_risks(df, target="target")
        self.assertTrue(res.has_risks)
        risk_types = {w.risk_type for w in res.warnings}
        self.assertIn("identical_to_target", risk_types)
        self.assertIn("suspicious_column_name", risk_types)
        self.assertIn("near_perfect_target_correlation", risk_types)
        self.assertIn("cannot guarantee", res.disclaimer)

    def test_clean_dataset_receives_high_quality_score(self) -> None:
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, size=80),
                "f2": rng.normal(5, 2, size=80),
                "cat": ["alpha", "beta"] * 40,
                "target": [0, 1] * 40,
            }
        )
        report = DataQuality().analyze(df, target="target")
        self.assertGreaterEqual(report.quality_score().overall_score, 85.0)
        self.assertIn(report.quality_score().grade, ("A", "B"))


if __name__ == "__main__":
    unittest.main()
