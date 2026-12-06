# MLQuality API Reference

## Package Overview

Top-level exports (`from mlquality import ...`):

- `DataQuality`, `DataQualityConfig`, `DataQualityReport`
- `ModelEvaluator`, `EvaluationConfig`, `EvaluationResult`
- `ModelComparison`, `ComparisonResult`
- Exceptions: `MLQualityError`, `DataValidationError`, `ConfigurationError`, `ModelEvaluationError`, `ReportingError`

---

## Dataset Quality (`mlquality.data`)

### Simple API

- `DataQuality(config: DataQualityConfig | None = None)`
  - `.analyze(data, *, target=None, task=None, expected_schema=None) -> DataQualityReport`
- `DataQualityReport`
  - `.missing_values() -> MissingValueResult`
  - `.duplicates() -> DuplicateResult`
  - `.outliers() -> OutlierResult`
  - `.validate_types() -> DataTypeValidationResult`
  - `.profile() -> DatasetProfileResult`
  - `.correlations() -> CorrelationResult`
  - `.target_analysis() -> TargetAnalysisResult | None`
  - `.leakage_risks() -> LeakageRiskResult`
  - `.quality_score() -> QualityScoreResult`
  - `.show()`, `.summary()`, `.to_dict()`, `.to_json()`
  - `.to_markdown()`, `.to_html(include_plots=True)`, `.to_pdf(output_path)`, `.save_report(output_path, format=None)`

### Functional & Configurable Submodules

- `MissingValueAnalyzer` / `analyze_missing_values(...)`
- `DuplicateDetector` / `detect_duplicates(...)`
- `OutlierDetector` / `detect_outliers(method="iqr" | "zscore" | "modified_zscore", ...)`
- `DataTypeValidator` / `validate_data_types(expected_schema=..., check_consistency=True)`
- `DatasetProfiler` / `profile_dataset(target=..., correlation_method="pearson" | "spearman")`
- `LeakageChecker` / `check_leakage_risks(data, target)`
- `compute_quality_score(...)`

---

## Model Evaluation (`mlquality.evaluation`)

### Simple API

- `ModelEvaluator(config: EvaluationConfig | None = None)`
  - `.evaluate(model, X_test, y_test, *, X_train=None, y_train=None, task=None, model_name=None) -> EvaluationResult`
- `EvaluationResult`
  - `.metrics() -> ClassificationMetricsResult | RegressionMetricsResult`
  - `.confusion_matrix() -> ConfusionMatrixResult`
  - `.roc_auc() -> RocAucResult`
  - `.classification_report() -> pd.DataFrame`
  - `.threshold_analysis() -> ThresholdAnalysisResult`
  - `.train_test_comparison() -> TrainTestComparisonResult | None`
  - `.overfitting_diagnosis() -> OverfittingDiagnosisResult | None`
  - `.show()`, `.summary()`, `.to_dict()`, `.to_json()`, `.save_report(...)`

### Multi-Model Comparison

- `ModelComparison(models: Mapping[str, Estimator], *, task=None)`
  - `.compare(X, y, *, scoring="f1", cv=5, metrics=None) -> ComparisonResult`
  - `.evaluate_on_holdout(X_test, y_test, *, scoring=None) -> ComparisonResult`

### Submodule Functions

- `evaluate_classification(...)`, `analyze_thresholds(...)`
- `evaluate_regression(...)`
- `compute_confusion_matrix(...)`
- `compute_roc_auc(...)`
- `run_cross_validation(...)`
- `compare_train_test(...)`, `diagnose_overfitting(...)`

---

## Visualization (`mlquality.visualization`)

- `plot_missing_values`, `plot_outliers`, `plot_correlation_heatmap`, `plot_target_distribution`
- `plot_confusion_matrix`, `plot_roc_curve`, `plot_threshold_curve`, `plot_model_comparison`, `plot_residuals`

---

## Reporting (`mlquality.reporting`)

- `render_data_report`, `save_data_report`
- `render_model_report`, `save_model_report`
- Supported formats: `"html"`, `"json"`, `"markdown"`, `"pdf"`
