"""Tests for ModelComparison, cross-validation, and overfitting diagnostics."""

from __future__ import annotations

import unittest

from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from mlquality.evaluation import ModelComparison
from mlquality.evaluation.cross_validation import run_cross_validation
from mlquality.evaluation.diagnostics import compare_train_test, diagnose_overfitting
from mlquality.utils.exceptions import ConfigurationError


class TestModelComparisonAndDiagnostics(unittest.TestCase):
    def test_classification_model_comparison_cv(self) -> None:
        X, y = make_classification(
            n_samples=150, n_features=6, n_informative=4, random_state=21
        )
        comparison = ModelComparison(
            models={
                "Logistic Regression": LogisticRegression(max_iter=500),
                "Random Forest": RandomForestClassifier(n_estimators=25, random_state=21),
                "Decision Tree": DecisionTreeClassifier(random_state=21),
            }
        )
        res = comparison.compare(X, y, scoring="f1", cv=4)
        self.assertEqual(res.task, "classification")
        self.assertEqual(len(res.table), 3)
        self.assertIn(res.best_model, comparison.models)
        self.assertIn("Model Comparison", res.summary())

    def test_multiclass_comparison_with_f1_alias_and_holdout(self) -> None:
        X, y = make_classification(
            n_samples=180,
            n_features=8,
            n_informative=5,
            n_redundant=2,
            n_classes=3,
            random_state=9,
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=9, stratify=y
        )
        m1 = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        m2 = RandomForestClassifier(n_estimators=20, random_state=9).fit(X_tr, y_tr)
        comp = ModelComparison({"LogReg": m1, "RF": m2})

        cv_res = comp.compare(X_tr, y_tr, scoring="f1", cv=3)
        self.assertEqual(len(cv_res.table), 2)

        holdout_res = comp.evaluate_on_holdout(X_te, y_te, scoring="accuracy")
        self.assertEqual(holdout_res.mode, "holdout")
        self.assertEqual(len(holdout_res.table), 2)

    def test_regression_comparison_and_overfitting_diagnostics(self) -> None:
        X, y = make_regression(
            n_samples=120, n_features=5, noise=10.0, random_state=3
        )
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=3)

        comp = ModelComparison(
            {
                "Linear": LinearRegression(),
                "RF": RandomForestRegressor(n_estimators=20, random_state=3),
            }
        )
        res = comp.compare(X_tr, y_tr, scoring="rmse", cv=3)
        self.assertEqual(res.task, "regression")
        # Ranked ascending for RMSE
        self.assertLessEqual(res.table.iloc[0]["rmse"], res.table.iloc[1]["rmse"])

        cv_single = run_cross_validation(LinearRegression(), X_tr, y_tr, cv=3)
        self.assertEqual(cv_single.cv_folds, 3)

        fitted = LinearRegression().fit(X_tr, y_tr)
        tt = compare_train_test(fitted, X_tr, y_tr, X_te, y_te)
        diag = diagnose_overfitting(train_test=tt, cv_result=cv_single)
        self.assertIn(diag.risk_level, ("low", "moderate", "high"))
        self.assertIn("not definitive proof", diag.disclaimer)

        with self.assertRaises(ConfigurationError):
            ModelComparison({})


if __name__ == "__main__":
    unittest.main()
