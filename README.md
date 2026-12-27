# MLQuality

**Analyze data quality. Evaluate models. Make better ML decisions.**

`mlquality` is a modular Python library that unifies pre-training **Dataset Quality** diagnostics and post-training **Model Evaluation** into one consistent, typed, and reproducible API.

---

## Why MLQuality?

Good model evaluation cannot compensate for poor-quality data, and a clean dataset does not guarantee a strong model. `mlquality` helps data scientists, ML engineers, and researchers inspect both stages with structured, read-only diagnostics:

1. **Before Training (`mlquality.data`)**
   - Missing value analysis with configurable severity thresholds
   - Exact and subset-based duplicate row detection
   - Statistical outlier detection (`iqr`, `zscore`, `modified_zscore`) — reported as observations for domain review, never blindly flagged as errors
   - Data type validation, schema checking, and category/value consistency checks
   - Dataset profiling, numeric feature correlations, and target imbalance analysis
   - Heuristic target-leakage risk screening (with explicit heuristic caveats)
   - Transparent composite Data Quality Score (0–100)

2. **After Training (`mlquality.evaluation`)**
   - Binary & multiclass classification metrics (accuracy, balanced accuracy, precision, recall, F1, log loss, class-wise reports)
   - Labeled confusion matrices with explicit class-label ordering
   - Binary & multiclass (OvR/OvO) ROC-AUC analysis & threshold sweeps
   - Regression metrics (`MAE`, `MSE`, `RMSE`, `R²`, `Explained Variance`, `Median AE`, `Max Error`, `MAPE`, residuals)
   - Multi-model comparison via k-fold cross-validation (`ModelComparison`) without touching holdout test sets
   - Train-test generalization gap & nuanced overfitting diagnostics

3. **Visualization & Multi-Format Reporting (`mlquality.visualization`, `mlquality.reporting`)**
   - Matplotlib charts for missing values, outliers, correlations, confusion matrices, ROC curves, threshold tradeoffs, residuals, and model comparisons
   - Export reports to **HTML**, **JSON**, **Markdown**, and **PDF**

---

## Installation

```bash
pip install mlquality
```

With visualization and rich reporting extras:

```bash
pip install "mlquality[all]"
```

For local development:

```bash
git clone https://github.com/mihirsolanki3/mlquality.git
cd mlquality
pip install -e ".[all,dev]"
```

---

## Quick Start

### 1. Dataset Quality (Simple API)

```python
import pandas as pd
from mlquality.data import DataQuality

df = pd.read_csv("bank_marketing.csv")

quality = DataQuality()
report = quality.analyze(df, target="subscribed")

report.missing_values().show()
report.duplicates().show()
report.outliers().show()
report.validate_types().show()
report.show()

# Export to HTML, JSON, Markdown, or PDF
report.save_report("data_quality_report.html")
report.save_report("data_quality_report.md")
report.save_report("data_quality_report.json")
report.save_report("data_quality_report.pdf")
```

### 2. Model Evaluation (Classification & Regression)

```python
from mlquality.evaluation import ModelEvaluator

evaluator = ModelEvaluator()
results = evaluator.evaluate(
    model=trained_model,
    X_test=X_test,
    y_test=y_test,
    X_train=X_train,   # optional: enables train-test gap & overfitting diagnostics
    y_train=y_train,
)

results.metrics().show()
results.confusion_matrix().show()
results.roc_auc().show()
results.show()

results.save_report("evaluation_report.html")
```

### 3. Model Comparison (Protecting Holdout Test Data)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from mlquality.evaluation import ModelComparison

comparison = ModelComparison(
    models={
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
    }
)

results = comparison.compare(X_train, y_train, scoring="f1", cv=5)
results.show()
```

### 4. Advanced Configuration

```python
from mlquality.data import DataQuality, DataQualityConfig
from mlquality.evaluation import EvaluationConfig, ModelEvaluator

data_cfg = DataQualityConfig(
    outlier_method="modified_zscore",
    outlier_threshold=3.5,
    expected_schema={"age": "int", "balance": "float"},
    correlation_threshold=0.80,
)
report = DataQuality(data_cfg).analyze(df, target="subscribed")

eval_cfg = EvaluationConfig(
    task="classification",
    average="macro",
    confusion_matrix_normalize="true",
)
eval_res = ModelEvaluator(eval_cfg).evaluate(model, X_test, y_test)
```

---

## Project Architecture

```text
mlquality/
├── data/            # Profiling, missing values, duplicates, outliers, validation, leakage, score
├── evaluation/      # Classification, regression, confusion matrix, ROC-AUC, CV, comparison, diagnostics
├── visualization/   # Data quality & model evaluation matplotlib plots
├── reporting/       # HTML, JSON, Markdown, and PDF report generators
└── utils/           # Input validators and custom exceptions
```

---

## License

Released under the [MIT License](LICENSE).
