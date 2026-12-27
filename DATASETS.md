# Example Datasets

The `dataset/` directory contains sample datasets used by the notebooks in `examples/`. They are **not** bundled into the published `mlquality` Python package (`pyproject.toml` includes only `mlquality*`). Before redistributing `dataset/` in a public repository or release archive, verify that you comply with each dataset's original license and attribution terms.

---

## 1. Online Retail (`dataset/Online Retail.xlsx`)

- **Used in**: `examples/01_dataset_quality_retail.ipynb`
- **Original source**: UCI Machine Learning Repository — *Online Retail* (ID 352), donated by Dr. Daqing Chen, School of Engineering, London South Bank University.
  - URL: https://archive.ics.uci.edu/dataset/352/online+retail
- **License / Terms**: Creative Commons Attribution 4.0 International (**CC BY 4.0**) per UCI Machine Learning Repository.
- **Required attribution**: Cite Chen, D., Sain, S. L., & Guo, K. (2012), *Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining*, Journal of Database Marketing & Customer Strategy Management, 19(3), 197–208.

---

## 2. Bank Marketing (`dataset/bank-full.csv`)

- **Used in**: `examples/02_classification_bank_campaign.ipynb`
- **Original source**: UCI Machine Learning Repository — *Bank Marketing* (ID 222), donated by Sérgio Moro, Paulo Cortez, and Paulo Rita.
  - URL: https://archive.ics.uci.edu/dataset/222/bank+marketing
- **License / Terms**: Creative Commons Attribution 4.0 International (**CC BY 4.0**) per UCI Machine Learning Repository.
- **Required attribution**: Cite Moro, S., Cortez, P., & Rita, P. (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems, 62, 22–31.
- **Modeling note**: Contains `duration` (last contact duration in seconds), which is a post-call attribute and is dropped prior to training in `examples/02_classification_bank_campaign.ipynb` to avoid target leakage for pre-call targeting.

---

## 3. New York City Airbnb Open Data 2019 (`dataset/AB_NYC_2019.csv`)

- **Used in**: `examples/03_regression_listing_prices.ipynb`
- **Original source**: Inside Airbnb (http://insideairbnb.com/) via Kaggle (*New York City Airbnb Open Data*, `dgomonov/new-york-city-airbnb-open-data`).
- **License / Terms**: Inside Airbnb publishes data under Creative Commons **CC0 1.0 Universal** (Public Domain Dedication) / Kaggle dataset terms. Verify current Kaggle and Inside Airbnb terms prior to commercial or third-party redistribution.
- **Required attribution**: Credit Inside Airbnb (`insideairbnb.com`) and the Kaggle dataset contributor when sharing derived analyses.

---

## 4. Titanic Sample (`dataset/titanic.csv`)

- **Used in**: `examples/csv_end_to_end_example.ipynb`
- **Original source**: Derived from classic Titanic passenger survival records (commonly distributed via OpenML / Seaborn / Kaggle Titanic).
- **License / Terms**: Verify the exact distribution source's terms before redistributing in public release archives.
