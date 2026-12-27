"""Tests for regression evaluation metrics and residual diagnostics."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from mlquality.evaluation import ModelEvaluator
from mlquality.evaluation.regression import RegressionMetricsResult, evaluate_regression
from mlquality.utils.exceptions import DataValidationError, ModelEvaluationError


class TestRegressionEvaluation(unittest.TestCase):
    def test_regression_evaluator(self) -> None:
        X, y = make_regression(
            n_samples=120, n_features=4, noise=5.0, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
        model = LinearRegression().fit(X_tr, y_tr)

        res = ModelEvaluator().evaluate(
            model=model, X_test=X_te, y_test=y_te, X_train=X_tr, y_train=y_tr
        )
        self.assertEqual(res.task, "regression")
        m = res.metrics()
        assert isinstance(m, RegressionMetricsResult)
        self.assertGreater(m.r2, 0.8)
        self.assertAlmostEqual(m.rmse ** 2, m.mse, places=5)
        self.assertIsNotNone(res.train_test_comparison())
        self.assertIn("Regression Metrics", res.summary())

        with self.assertRaises(ModelEvaluationError):
            res.confusion_matrix()

        with self.assertRaises(ModelEvaluationError):
            res.roc_auc()

    def test_mape_handles_zero_targets_gracefully(self) -> None:
        res_with_zero = evaluate_regression(np.array([0.0, 2.0, 4.0]), np.array([0.5, 2.0, 3.5]))
        self.assertIsNone(res_with_zero.mape)

        res_nonzero = evaluate_regression(np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 4.0]))
        self.assertEqual(res_nonzero.mape, 0.0)

        with self.assertRaises(DataValidationError):
            evaluate_regression([], [])

        with self.assertRaises(DataValidationError):
            evaluate_regression([1.0, np.nan], [1.0, 2.0])

        with self.assertRaises(DataValidationError):
            evaluate_regression([1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main()
