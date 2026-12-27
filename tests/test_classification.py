"""Tests for binary and multiclass classification evaluation."""

from __future__ import annotations

import unittest

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from mlquality.evaluation import EvaluationConfig, ModelEvaluator
from mlquality.evaluation.classification import (
    ClassificationMetricsResult,
    analyze_thresholds,
    evaluate_classification,
)
from mlquality.evaluation.confusion_matrix import (
    compute_confusion_matrix,
    resolve_class_labels,
)
from mlquality.utils.exceptions import (
    ConfigurationError,
    DataValidationError,
    ModelEvaluationError,
)


class TestClassificationEvaluation(unittest.TestCase):
    def test_binary_classification_evaluator(self) -> None:
        X, y = make_classification(
            n_samples=160, n_features=6, n_informative=4, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        model = LogisticRegression(max_iter=500).fit(X_tr, y_tr)

        evaluator = ModelEvaluator()
        res = evaluator.evaluate(
            model=model,
            X_test=X_te,
            y_test=y_te,
            X_train=X_tr,
            y_train=y_tr,
        )
        self.assertEqual(res.task, "classification")
        metrics = res.metrics()
        assert isinstance(metrics, ClassificationMetricsResult)
        self.assertGreater(metrics.accuracy, 0.5)
        self.assertIsNotNone(metrics.roc_auc)
        self.assertEqual(res.confusion_matrix().matrix.shape, (2, 2))
        self.assertTrue(res.roc_auc().available)
        self.assertIsNotNone(res.threshold_analysis().best_f1_threshold)
        self.assertIsNotNone(res.train_test_comparison())
        self.assertIsNotNone(res.overfitting_diagnosis())
        self.assertFalse(res.classification_report().empty)

    def test_multiclass_and_undefined_metrics(self) -> None:
        X, y = make_classification(
            n_samples=180,
            n_features=8,
            n_informative=5,
            n_redundant=2,
            n_classes=3,
            random_state=11,
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=11, stratify=y
        )
        model = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        res = ModelEvaluator(
            EvaluationConfig(labels=[0, 1, 2], average="macro")
        ).evaluate(model, X_te, y_te)
        multiclass_metrics = res.metrics()
        assert isinstance(multiclass_metrics, ClassificationMetricsResult)
        self.assertFalse(multiclass_metrics.is_binary)
        self.assertEqual(res.confusion_matrix().labels, [0, 1, 2])
        self.assertTrue(res.roc_auc().available)
        self.assertEqual(len(res.roc_auc().per_class_auc), 3)

        # Undefined metric case (class 2 never predicted)
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 1, 0])
        cls_res, _ = evaluate_classification(y_true, y_pred, labels=[0, 1, 2])
        self.assertEqual(cls_res.per_class_report["2"]["precision"], 0.0)

        # Threshold analysis raises on multiclass
        with self.assertRaises(ModelEvaluationError):
            res.threshold_analysis()

    def test_decision_function_only_model_and_label_ordering(self) -> None:
        X, y = make_classification(
            n_samples=120, n_features=5, n_informative=3, random_state=5
        )
        model = LinearSVC(random_state=5).fit(X, y)
        res = ModelEvaluator().evaluate(model, X, y)
        self.assertTrue(res.roc_auc().available)
        self.assertEqual(res.roc_auc().score_source, "decision_function")

        cm = compute_confusion_matrix(["b", "a", "b"], ["a", "a", "b"], labels=["b", "a"])
        self.assertEqual(list(cm.to_dataframe().index), ["true_b", "true_a"])

        # Numeric labels should sort numerically (0, 1, 2, 10), not lexicographically
        self.assertEqual(resolve_class_labels([10, 2, 0, 1]), [0, 1, 2, 10])

        # Normalized confusion matrix and validation errors
        cm_norm = compute_confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], normalize="true")
        self.assertAlmostEqual(float(cm_norm.matrix[0].sum()), 1.0)

        with self.assertRaises(DataValidationError):
            compute_confusion_matrix([], [])

        with self.assertRaises(DataValidationError):
            compute_confusion_matrix([0, 1], [0])

        with self.assertRaises(ConfigurationError):
            compute_confusion_matrix([0, 1], [0, 1], normalize="invalid")  # type: ignore[arg-type]

        with self.assertRaises(ConfigurationError):
            evaluate_classification([0, 1], [0, 1], pos_label=99)

        with self.assertRaises(ConfigurationError):
            analyze_thresholds([0, 1], [0.2, 0.8], pos_label=99)

        with self.assertRaises(DataValidationError):
            analyze_thresholds([0, 1], [0.2])

        thr = analyze_thresholds([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9], thresholds=[0.3, 0.5])
        self.assertEqual(len(thr.records), 2)

        with self.assertRaises(ConfigurationError):
            analyze_thresholds([0, 1], [0.2, 0.8], thresholds=[])

        with self.assertRaises(DataValidationError):
            analyze_thresholds([0, 1], [0.2, np.inf])

        # Custom labels reversed vs model.classes_ still indexes positive class column correctly
        class _DummyModel:
            classes_ = np.array([0, 1])

        proba_2d = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        thr_reordered = analyze_thresholds(
            [0, 0, 1, 1],
            proba_2d,
            labels=[1, 0],
            pos_label=1,
            thresholds=[0.5],
            model=_DummyModel(),
        )
        self.assertEqual(thr_reordered.records[0]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
