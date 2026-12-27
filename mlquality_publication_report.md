# MLQuality (`v0.1.0`) — Complete Technical Features, Logic & Rules Report

**Prepared for External Library Evaluation & Publication Review**

---

## 1. Purpose, Architecture & Design Principles

**MLQuality** is a modular Python toolkit that unifies **pre-training dataset quality diagnostics** and **post-training machine learning model evaluation** into one consistent, typed, and reproducible workflow.

The library is structured into four functional pillars supported by shared validation utilities:
- **Dataset Quality Diagnostics**: Profiling, missingness, duplicates, statistical outliers, data type/schema validation, correlations, target analysis, heuristic leakage screening, and composite scoring.
- **Model Evaluation & Comparison**: Binary/multiclass classification metrics, confusion matrices, ROC-AUC analysis, decision threshold sweeps, regression metrics, cross-validation, multi-model ranking, and overfitting diagnostics.
- **Visualization**: Nine publication-ready Matplotlib charts covering data diagnostics and model evaluation.
- **Multi-Format Reporting**: Self-contained export to **HTML**, **JSON**, **Markdown**, and **PDF**.

### Core Engineering Principles
1. **Dual-Level API**: Every capability is accessible both through high-level one-call orchestrators (for rapid diagnostics) and standalone configurable analyzers (for granular pipeline integration).
2. **Read-Only, Non-Destructive Diagnostics**: All checks inspect inputs without mutating, filtering, dropping, or imputing user datasets or altering fitted estimators.
3. **Non-Judgmental Outlier Reporting**: Outliers are reported as statistical observations under explicit methods and thresholds rather than automatically labeled as data errors.
4. **Explicit Heuristic Boundaries**: Leakage screening and overfitting diagnostics carry mandatory disclaimers explaining what automated checks can and cannot guarantee.
5. **Holdout Test Protection**: Multi-model selection uses k-fold cross-validation on training/development data only, ensuring holdout test sets stay untouched until final evaluation.
6. **Unified Output Contract**: Every diagnostic result provides a plain-text summary, console display output, tabular data-frame view (where applicable), normalized dictionary, and formatted JSON output, with top-level reports also supporting in-memory rendering or disk export to HTML, Markdown, JSON, and PDF.

```mermaid
flowchart LR
    A["Tabular Input Dataset"] --> B["Stage 1: Pre-Training Data Quality Diagnostics"]
    B --> B1["Dataset & Target Profiling"]
    B --> B2["Missingness & Duplicates"]
    B --> B3["Statistical Outliers & Type Validation"]
    B --> B4["Heuristic Leakage Screening & Quality Score"]

    C["Candidate / Fitted Models"] --> D["Stage 2: Post-Training Model Evaluation"]
    D --> D1["Cross-Validated Model Comparison"]
    D --> D2["Classification & Regression Metrics"]
    D --> D3["Confusion Matrix, ROC-AUC & Threshold Sweep"]
    D --> D4["Generalization Gap & Overfitting Diagnostics"]

    B1 & B2 & B3 & B4 & D1 & D2 & D3 & D4 --> E["Stage 3: Visualizations & Multi-Format Reports (HTML / JSON / Markdown / PDF)"]
```

---

## 2. Input Handling, Task Inference & Error Rules

### 2.1 Accepted Inputs & Normalization Rules
- **Tabular datasets**: Accepts tabular data frames, column-to-values mappings, or 2-dimensional numeric arrays (automatically generating sequential feature names when headers are absent). Empty tables (zero rows or zero columns) are rejected unless explicitly permitted.
- **Column subset selection**: Column-scoped checks default to all columns when unspecified, reject a single string passed instead of a column sequence, deduplicate repeated column names while preserving order, verify every column exists, and reject empty column sequences.
- **Model feature & target matrices**: Accepts 2-dimensional feature tables/arrays paired with 1-dimensional target vectors (or single-column tables), verifying non-empty inputs and exact sample-count alignment.
- **Model collections**: Multi-model comparison requires a non-empty mapping of unique, non-empty string display names to estimators exposing a prediction interface.
- **Serialization rules**: Recursively converts platform-specific integers, floats (mapping `NaN` and `Infinity` to JSON `null`), booleans, timestamps (to ISO-8601 strings), arrays, series, tables, nested mappings, and sequences into JSON-safe Python primitives, falling back to string conversion for custom objects.

### 2.2 Automatic ML Task Inference Rules
When a task type is not explicitly specified, the library determines whether the problem is **Classification** or **Regression** using a strict three-tier priority order:
1. **Explicit user override**: An explicit `"classification"` or `"regression"` setting (case-insensitive) takes highest precedence; any other string triggers a configuration error.
2. **Estimator metadata inspection**: If a model is supplied, standard scikit-learn estimator classification and regression capability tags are checked next.
3. **Target distribution & data-type heuristics** (evaluated on non-missing target values; rejects all-missing targets):
   - Boolean, categorical, string, or generic object text targets → **Classification**
   - Integer targets with `<= 20` unique values → **Classification**; `> 20` unique values → **Regression**
   - Floating-point targets with `<= 2` unique whole-number values (e.g., `0.0` and `1.0`) → **Classification**; otherwise → **Regression**

### 2.3 Categorized Error Rules
Failures are classified into four specific error types so automated ML pipelines can distinguish bad data, bad settings, model failures, and export failures:
- **Data validation errors**: Empty datasets or arrays, wrong array dimensions, mismatched row/sample counts, missing columns, non-numeric values in regression targets/predictions, or missing (`NaN`/`None`) and non-finite values in evaluation vectors.
- **Configuration errors**: Out-of-range thresholds, warning thresholds exceeding critical thresholds, unsupported averaging/normalization/outlier/correlation/report-format options, invalid schema mappings, empty label or threshold lists, cross-validation fold counts `< 2`, or invalid model dictionaries.
- **Model evaluation errors**: Null or unfitted estimators missing prediction capabilities, runtime failures during prediction or cross-validation, requesting binary-only threshold sweeps on multiclass problems, invalid probability array dimensions, or requesting classification/regression-specific artifacts on the wrong task type.
- **Reporting errors**: Missing optional Matplotlib dependency when generating charts, or omitting a destination file path when exporting a PDF report.

---

## 3. Stage 1 — Pre-Training Dataset Quality Diagnostics

All pre-training checks can be run individually or orchestrated in one pass with configurable thresholds, schema expectations, correlation settings, and leakage cutoffs.

### 3.1 Missing Value Analysis
- **Logic**: Counts missing values per column (or across a chosen column subset) and across all cells in the dataset, computes percentages, sorts columns descending by missing count, and provides a filtered view of affected columns only.
- **Rules & Default Thresholds**:
  - Configurable warning threshold (`5%`) and critical threshold (`30%`), constrained to `0% – 100%` with warning ≤ critical.
  - Per-column severity assignment from missing ratio $r = \text{missing\_count} / \text{total\_rows}$:
    - $r = 0$: **None**
    - $0 < r < 5\%$: **Low**
    - $5\% \le r < 30\%$: **Warning**
    - $r \ge 30\%$: **Critical**

### 3.2 Duplicate Row Detection
- **Logic**: Detects exact full-row duplicates or duplicates evaluated over a chosen subset of key columns, reporting total duplicate rows, duplicate percentage, unique row count, number of distinct duplicate groups, and sample duplicate row indices (configurable limit, default `100`).
- **Rules**:
  - Supports keeping the first occurrence (default), keeping the last occurrence, or flagging every row belonging to any duplicate group (`keep=False`).
  - Even when all members of a duplicate group are flagged, the unique row count reflects one representative per distinct group.

### 3.3 Statistical Outlier Detection
- **Scope**: Inspects numeric columns only (automatically excluding boolean columns). During full dataset audits, the target column is excluded from feature outlier counts so target distribution is profiled separately. Columns with fewer than `4` non-missing values are safely skipped (`0` outliers, undefined bounds).
- **Supported Methods & Default Thresholds**:
  1. **Interquartile Range (IQR)** — *Default threshold: `1.5`*
     - Computes first and third quartiles ($Q_1, Q_3$) and $\text{IQR} = Q_3 - Q_1$.
     - Flags values outside $[Q_1 - t \cdot \text{IQR},\; Q_3 + t \cdot \text{IQR}]$.
  2. **Standard Z-Score** — *Default threshold: `3.0`*
     - Computes mean ($\mu$) and population standard deviation ($\sigma$).
     - Flags values where $|x - \mu| / \sigma > t$; bounds are $[\mu - t\sigma,\; \mu + t\sigma]$. If $\sigma = 0$, no outliers are flagged.
  3. **Modified Z-Score (Iglewicz & Hoaglin MAD)** — *Default threshold: `3.5`*
     - Computes median ($\tilde{x}$) and Median Absolute Deviation ($\text{MAD} = \text{median}(|x - \tilde{x}|)$).
     - Flags values where $0.6745 \cdot |x - \tilde{x}| / \text{MAD} > t$; bounds are $[\tilde{x} - \frac{t \cdot \text{MAD}}{0.6745},\; \tilde{x} + \frac{t \cdot \text{MAD}}{0.6745}]$. If $\text{MAD} = 0$, no outliers are flagged.
- **Output Rules**: Thresholds must be strictly positive. Columns are ranked descending by outlier count (with a filter for outlier-containing columns), reporting bounds, minimum/maximum outlier values, up to `25` sample indices by default, and a mandatory non-judgmental observation note.

### 3.4 Data Type, Schema & Consistency Validation
- **Optional Schema Enforcement**:
  - Compares dataset columns against a user-supplied `{column: expected_type}` schema supporting flexible aliases (`numeric`/`number`, `int`/`integer`, `float`, `string`/`str`, `category`, `categorical`, `bool`/`boolean`, `datetime`).
  - Missing expected columns and incompatible types are flagged with **Error** severity; overall schema validity passes only when zero Error-level issues exist.
- **Automated Column Consistency Rules** (can be toggled on/off; text checks inspect up to `2,000` non-missing samples per column):
  - **All-missing column** *(Warning)*: Zero non-missing values present.
  - **Constant / zero-variance column** *(Info)*: Only one unique non-missing value present.
  - **Mixed Python types** *(Warning)*: Generic object columns containing more than one underlying runtime value type (e.g., integers mixed with text strings).
  - **Numeric data stored as text** *(Warning)*: $\ge 90\%$ of sampled values parse as numbers after stripping commas and `$` signs (short-circuits remaining string checks on that column).
  - **Boolean tokens stored as text** *(Info)*: Column contains at most two unique lowercased values drawn exclusively from `{"true", "false", "yes", "no", "y", "n", "0", "1"}`.
  - **Datetime values stored as text** *(Warning)*: $\ge 90\%$ of sampled values parse cleanly as timestamps/dates.
  - **Inconsistent categories** *(Warning)*: Multiple distinct raw text values collapse to the same trimmed, lowercased representation (e.g., `"Admin "` vs `"admin"`, reporting up to `5` example groups).
  - **High-cardinality text/identifier** *(Info)*: At least `20` non-missing values with uniqueness ratio $\ge 90\%$ (configurable within `(0.0, 1.0]`).

### 3.5 Dataset Profiling, Feature Correlations & Target Analysis
- **Dataset & Column Profiling**:
  - Reports row count, column count, memory footprint (bytes and MB), and column counts grouped into numeric, categorical/text, boolean, and datetime types.
  - Computes non-missing count, missing count, and unique count for every column; adds mean, sample standard deviation, min, 25th percentile, median, 75th percentile, max, and skewness (`n >= 3`) for numeric columns, or top value and frequency for non-numeric columns.
- **Numeric Feature Correlations**:
  - Computes Pearson (default) or Spearman pairwise correlations across non-boolean numeric features (excluding the target column; returns an empty matrix if fewer than `2` numeric features exist).
  - Extracts upper-triangular pairs where $|r| \ge 0.85$ (configurable within `(0.0, 1.0]`), sorted descending by $|r|$.
- **Target Variable Analysis** (when a target column is provided):
  - **Classification targets**: Reports per-class counts, percentages, majority-to-minority class ratio (when $\ge 2$ classes exist), and sets an **Imbalanced** flag when the ratio meets or exceeds `3.0x` (configurable `>= 1.0`).
  - **Regression targets**: Reports mean, sample standard deviation, minimum, median, maximum, and skewness.

### 3.6 Heuristic Target-Leakage Risk Screening
Skipped cleanly when no target column is provided. Otherwise evaluates every non-target feature against five heuristic rules (all three configurable thresholds are validated within `[0.5, 1.0]`) and includes a mandatory disclaimer noting that temporal, pipeline, or domain leakage requires human review:

| Heuristic Check | Severity | Trigger Condition |
| :--- | :--- | :--- |
| **Identical to Target** | High | At least `10` jointly non-missing rows and string-cast feature values match target identically (short-circuits further checks on that column) |
| **Suspicious Feature Name** | Medium | Lowercased column name contains leakage-associated tokens (`target`, `label`, `outcome`, `ground_truth`, `y_true`, `actual`, `leak`, `future`, `post_`, `after_`, `prediction`, `predicted`) |
| **Near-Perfect Target Correlation** | High | Numeric feature vs. numeric (or factorized binary) target across `>= 10` non-constant pairs with $\|r\| \ge 0.95$ |
| **Deterministic Target Mapping** | High | Discrete feature (`>= 20` joint rows, `2` to `min(100, n/3)` unique categories, `>= 2` target classes) achieves $\ge 98\%$ sample-weighted conditional target purity |
| **Unique Identifier Memorization Risk** | Low | Text or integer column across `>= 20` joint rows has uniqueness ratio $\ge 98\%$ |

### 3.7 Composite Data Quality Score (`0 – 100`)
Produces an overall score, letter grade (`A`: $\ge 90$, `B`: $\ge 80$, `C`: $\ge 70$, `D`: $\ge 60$, `F`: $< 60$), component scores, and plain-text deduction reasons:

- **Component Formulas**:
  - **Completeness**: $\max(0,\; 100 - \text{Overall Missing \%} \times 2.0)$
  - **Uniqueness**: $\max(0,\; 100 - \text{Duplicate \%} \times 2.0)$
  - **Validity**: $\max(0,\; 100 - (25 \times \text{Errors} + 10 \times \text{Warnings} + 3 \times \text{Info Notices}))$
  - **Outlier Stability**: $\max(50,\; 100 - \text{Mean Column Outlier \%} \times 2.5)$ (or `100` if no numeric features analyzed; floored at `50` so valid skewed distributions do not unfairly penalize datasets)
  - **Leakage Safety** *(when target is supplied)*: $\max(0,\; 100 - (30 \times \text{High Risks} + 15 \times \text{Medium Risks} + 5 \times \text{Low Risks}))$
- **Component Weights**:
  - **With Target**: Completeness `30%`, Uniqueness `20%`, Validity `25%`, Outlier Stability `10%`, Leakage Safety `15%`.
  - **Without Target**: Completeness `35%`, Uniqueness `25%`, Validity `30%`, Outlier Stability `10%`.

---

## 4. Stage 2 — Post-Training Model Evaluation & Comparison

Supports configurable evaluation settings (explicit task, averaging mode, positive class label, explicit class label order, confusion-matrix normalization, and custom probability thresholds) as well as standalone metric calculators.

### 4.1 Classification Evaluation & Threshold Analysis
- **Label Ordering Rules**: Class labels are resolved deterministically in priority order: (1) explicit user-provided label list, (2) estimator's learned class list if it covers all observed true and predicted labels, or (3) sorted unique observed labels (with safe type-and-string fallback ordering for mixed label types).
- **Averaging & Positive Label Rules**:
  - Defaults to `"binary"` when $\le 2$ classes are resolved and `"weighted"` for multiclass targets; supports `"binary"`, `"micro"`, `"macro"`, and `"weighted"`; rejects `"binary"` averaging on multiclass targets.
  - Positive class label defaults to the second resolved label in binary problems (or the first if single-class) and must exist in the resolved label set when binary averaging is used.
- **Metrics Computed**:
  - Accuracy, Balanced Accuracy, Precision, Recall, F1-Score (with zero-division safely returning `0.0`), Log Loss (computed when probability estimates are supplied and at least `2` distinct classes appear in true labels; gracefully returns unavailable on incompatible probability shapes), ROC-AUC, and a full class-wise precision, recall, F1, and support table.
- **Binary Decision Threshold Sweep**:
  - Automatically runs for binary classifiers when probability estimates are available (and can be invoked standalone).
  - Validates that probability arrays are finite and correctly aligned with the positive class column (consulting the estimator's learned class order when available so custom label orderings cannot misindex probability columns).
  - Supports 1-dimensional positive-class probabilities or 2-column probability matrices.
  - Sweeps `[0.1, 0.2, ..., 0.9]` by default (or any non-empty user list strictly inside `[0.0, 1.0]`), recording Accuracy, Precision, Recall, F1, and Predicted Positive Rate at each threshold and identifying the threshold maximizing F1.

### 4.2 Confusion Matrix & ROC-AUC Logic
- **Confusion Matrix**:
  - Computes labeled matrices (`true_<label>` rows × `pred_<label>` columns) using the deterministic class label ordering, supporting unnormalized counts (`None`) or normalization by true rows (`"true"`), predicted columns (`"pred"`), or all samples (`"all"`).
  - Computes exact per-class True Positives, False Positives, False Negatives, and True Negatives from the unnormalized count matrix.
- **ROC-AUC & Curve Extraction**:
  - Automatically extracts confidence scores from predicted probabilities first, falling back to continuous decision-function margins when probabilities are absent.
  - Returns a structured unavailable status with an explicit reason (rather than crashing) when scores are absent, `y_true` contains fewer than `2` classes, scores contain `NaN`, or score dimensions do not match the number of classes.
  - **Binary mode**: Accepts 1-dimensional scores, `(n, 1)` arrays, or `(n, 2)` probabilities (indexing the positive class) and extracts ROC curve coordinates and AUC.
  - **Multiclass mode**: Requires 2-dimensional `(n, n_classes)` scores; supports One-vs-Rest (`ovr`, default) and One-vs-One (`ovo`) macro and weighted ROC-AUC. If multiclass scores contain negatives or rows do not sum to `1.0` (`±0.001`), applies numerically stable softmax conversion before computing ROC-AUC and per-class One-vs-Rest curves (skipping any class with zero or all positive instances, and preserving infinite endpoint thresholds).

### 4.3 Regression Evaluation Logic
- **Validation**: Coerces true and predicted values to finite 1-dimensional numeric arrays, rejecting non-numeric, empty, wrong-dimension, mismatched-length, or `NaN`/`Inf` inputs.
- **Metrics Computed**:
  - Mean Absolute Error (`MAE`), Mean Squared Error (`MSE`), Root Mean Squared Error (`RMSE`), Coefficient of Determination ($R^2$), Explained Variance, Median Absolute Error (`Median AE`), Max Error, Mean Absolute Percentage Error (`MAPE` — computed only when all true values are non-zero, otherwise cleanly marked unavailable to prevent division-by-zero distortion), and residual distribution statistics (`mean`, `std`, `min`, `max`, plus raw residuals $y_{\text{true}} - y_{\text{pred}}$).

### 4.4 Cross-Validation & Multi-Model Comparison
- **Cross-Validation Rules**:
  - Uses shuffled stratified k-fold splitting (fixed seed `42`) for classification and shuffled k-fold splitting for regression, or accepts any custom splitter (`>= 2` folds).
  - Supports default metric bundles (Classification: Accuracy, Precision, Recall, F1, plus ROC-AUC automatically when the estimator provides probabilities or decision scores; Regression: MAE, MSE, RMSE, $R^2$), a single metric string, a list of metric names, or custom scorer mappings.
  - Automatically un-negates regression error scorers (`mae`, `mse`, `rmse`) back to positive values and maps multiclass classification metrics (`precision`, `recall`, `f1`, `roc_auc`) to weighted averages with explanatory notes.
  - Records cross-validated test and training means, standard deviations, per-fold scores, and mean fit/score durations.
- **Model Comparison & Ranking Rules**:
  - **Cross-Validation Mode (Recommended)**: Clones and cross-validates every candidate estimator on training/development data only, protecting holdout test data from leakage. Default ranking metric is `f1` for classification and automatically adjusts to `r2` for regression when left at default.
  - **Holdout Mode**: Evaluates already-fitted estimators on a held-out test split.
  - **Ranking**: Sorts lower-is-better metrics (`mae`, `mse`, `rmse`, `log_loss`) ascending and all higher-is-better metrics descending (placing missing/`NaN` scores last), designating the top row as the best model.

### 4.5 Generalization Gap & Overfitting Diagnostics
Can be driven from pre-computed train/test comparisons, cross-validation results (using fold training vs. validation means), or automatically by running 5-fold CV on a supplied estimator and training set:
- **Train-Test Comparison**: Evaluates core metrics (`accuracy` and `f1` for classification; `r2` and `rmse` for regression) on both training and test splits.
- **Generalization Gap Convention**: Computes `Train Score - Test Score` for accuracy/F1/$R^2$, and `Test Error - Train Error` for RMSE, so a **positive gap always indicates worse generalization on unseen data**.
- **Risk Classification Rules** (evaluated on primary metric: F1 for classification, $R^2$ for regression):
  - **High Risk**: $\text{gap} \ge 0.12$
  - **Moderate Risk**: $0.05 \le \text{gap} < 0.12$
  - **Low Risk**: $\text{gap} < 0.05$
- **Nuanced Multi-Signal Rules**:
  - If validation/test score $< 0.55$ on Accuracy, F1, or $R^2$, adds an indicator noting potential **underfitting or feature limitations**.
  - If cross-validation standard deviation $\ge 0.05$, flags **split sensitivity** and escalates `"low"` risk to `"moderate"`.
  - Optionally computes 4-point **learning curves** (`30%` to `100%` of training data) to help diagnose whether additional samples improve generalization.
  - Attaches an explicit disclaimer noting that a train-validation gap is a warning indicator rather than definitive proof of overfitting.

---

## 5. Stage 3 — Visualization & Multi-Format Reporting

### 5.1 Built-In Diagnostic Charts (Matplotlib)
Optional visualization module (raises an informative reporting error if Matplotlib is not installed):
- **4 Data Quality Charts**:
  1. Horizontal severity-colored missing-value bar chart (gracefully displays a clean empty-state message when zero values are missing).
  2. Multi-panel outlier boxplots (showing up to `4` affected numeric columns by default).
  3. Numeric feature correlation heatmap (capped at the first `15` numeric columns for readability).
  4. Target distribution bar chart for classification targets (with clean summary fallback for regression targets).
- **5 Model Evaluation Charts**:
  1. Annotated confusion matrix heatmap (supports integer counts and normalized floating-point cells).
  2. Binary or multiclass One-vs-Rest ROC curves with random baseline (`AUC = 0.500`) and graceful unavailable-state handling.
  3. Classification threshold tradeoff curves (Precision, Recall, F1) with a vertical dashed marker at the optimal F1 threshold.
  4. Horizontal model-comparison leaderboard chart (ranking the top model at the top).
  5. Predicted-vs-residuals scatter plot with a horizontal zero-error reference line.

### 5.2 Multi-Format Report Export
Supports rendering in memory or saving directly to disk, inferring format from file extensions (`.html`/`.htm`, `.json`, `.md`/`.markdown`, `.pdf`) and defaulting to HTML when unspecified:
- **HTML**: Self-contained responsive HTML5 document with KPI summary cards, key-value grids, horizontally scrollable tables, styled advisory callouts, and base64-embedded PNG charts (`130 DPI`).
- **Markdown**: GitHub-flavored Markdown with bulleted summaries, pipe-escaped tables, and blockquoted advisory notes.
- **JSON**: Standardized `2`-space indented JSON payload.
- **PDF**: Multi-page PDF containing monospaced text summary pages followed by full-resolution chart pages (using Matplotlib's PDF backend), with a built-in pure-Python PDF-1.4 text fallback writer when Matplotlib is unavailable.

---

## 6. Verification & Publication Readiness Summary

- **Automated Test Suite**: All **21** unit tests across 9 test modules pass, covering missing values, duplicates, all three outlier methods, schema and consistency validation, dataset profiling, leakage screening, composite quality scoring, binary and multiclass classification, decision-function-only models, threshold sweeps, regression metrics (including zero-target MAPE handling), model comparison, overfitting diagnostics, plotting, and HTML/JSON/Markdown/PDF export.
- **Packaging & Dependencies**: Built cleanly into source (`tar.gz`) and wheel (`whl`) distributions for `v0.1.0`, declaring only actively used core dependencies (`numpy`, `pandas`, `scikit-learn`, `scipy`) and optional extras (`matplotlib` for `viz` and `reports`).
- **End-to-End Real-World Notebooks**: Executed cleanly across untouched public datasets before optional cleaning or modeling:
  1. **UCI Online Retail** (`541,909` rows): Pre-training data quality audit, mixed-type/cancellation inspection, post-inspection cleaning comparison, and HTML/PDF/JSON export.
  2. **UCI Bank Marketing** (`45,211` rows): Dataset validation, `7.55x` class imbalance analysis, post-call `duration` leakage removal, 5-fold CV comparison, holdout evaluation, and HTML/PDF export.
  3. **NYC Airbnb Open Data** (`48,895` rows): Price profiling, IQR & Modified Z-Score outlier investigation, identifier leakage screening, regression model comparison, residual diagnostics, and HTML/PDF export.
  4. **Titanic CSV Sample** (`1,000` rows): End-to-end CSV ingestion, automated quality gates, leak-free preprocessing pipelines, model selection, and HTML reporting.
