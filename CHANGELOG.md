# Changelog

All notable changes to `mlquality` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-04

### Added
- **Dataset Quality (`mlquality.data`)**
  - `DataQuality`, `DataQualityConfig`, and `DataQualityReport` unified simple & advanced APIs
  - Missing value analyzer (`MissingValueAnalyzer`, `analyze_missing_values`)
  - Duplicate row detector (`DuplicateDetector`, `detect_duplicates`)
  - Non-judgmental statistical outlier detector supporting `iqr`, `zscore`, and `modified_zscore` (`OutlierDetector`, `detect_outliers`)
  - Data type, schema, and category consistency validator (`DataTypeValidator`, `validate_data_types`)
  - Dataset profiler with numeric correlations and target distribution/imbalance analysis (`DatasetProfiler`, `profile_dataset`)
  - Heuristic leakage risk screener with explicit disclaimers (`LeakageChecker`, `check_leakage_risks`)
  - Transparent composite Data Quality Score (`compute_quality_score`)
- **Model Evaluation (`mlquality.evaluation`)**
  - `ModelEvaluator`, `EvaluationConfig`, and `EvaluationResult` for classification (binary & multiclass) and regression
  - Classification metrics, class-wise reports, and binary threshold sweep analysis
  - Regression metrics (`MAE`, `MSE`, `RMSE`, `R²`, `Explained Variance`, `Median AE`, `Max Error`, `MAPE`, residuals)
  - Labeled confusion matrix and ROC-AUC / ROC curve extraction
  - Cross-validation wrapper (`run_cross_validation`) and multi-model comparison (`ModelComparison`)
  - Train-test generalization gap & overfitting diagnostics (`compare_train_test`, `diagnose_overfitting`)
- **Visualization & Reporting (`mlquality.visualization`, `mlquality.reporting`)**
  - Matplotlib plotting functions for data diagnostics and model evaluation
  - Multi-format report generation and export (`HTML`, `JSON`, `Markdown`, `PDF`)
