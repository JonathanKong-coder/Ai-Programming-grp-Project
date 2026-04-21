# AI Programming Group Project - Hong Kong Housing Prices

Predict Hong Kong housing transaction prices using public data from `data.gov.hk`.

## What is implemented

- End-to-end ML pipeline (ingestion -> feature engineering -> model training -> report generation).
- Config-driven ingestion from `data.gov.hk` public dataset sources.
- Scatter-graph analysis output for quick exploratory data analysis.
- Two starter models: Linear Regression and Random Forest.
- Time-based train/test split for realistic evaluation.

## Project structure

```
.
├── configs/
│   └── config.yaml
├── docs/
│   ├── milestones.md
│   └── project_scope.md
├── scripts/
│   ├── run_pipeline.py
│   └── predict_future.py
├── src/
│   └── hk_housing/
│       ├── config.py
│       ├── features.py
│       ├── ingestion.py
│       ├── modeling.py
│       ├── pipeline.py
│       └── reporting.py
├── tests/
│   ├── conftest.py
│   └── test_pipeline_smoke.py
└── requirements.txt
```

## Requirements

- **Python 3.8+** (not Python 2)

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python3 scripts/run_pipeline.py --config configs/config.yaml --project-root .
```

Expected outputs:
- `data/processed/training_table.csv`
- `models/best_model.joblib`
- `reports/metrics.json`
- `reports/metrics.md`
- `reports/predictions.csv`
- `reports/future_predictions.csv` (after running future prediction script)
- `reports/scatter_area_vs_price.png`
- `reports/scatter_time_vs_price.png`

## Predict for future years

1. Train or retrain the model:

```bash
PYTHONPATH=src python3 scripts/run_pipeline.py --config configs/config_rvd_live.yaml --project-root .
```

2. Prepare an input CSV (for example `data/processed/future_inputs.csv`) with columns:

`transaction_date,district,property_type,saleable_area_sqft`

3. Generate predictions:

```bash
PYTHONPATH=src python3 scripts/predict_future.py --input-csv data/processed/future_inputs.csv --project-root . --output-csv reports/future_predictions.csv
```

The output `reports/future_predictions.csv` includes your original input fields and `predicted_price_hkd`.

## Run tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Data sources (data.gov.hk only)

`configs/config.yaml` is preconfigured with the RVD property market monthly dataset published via data.gov.hk.
Update `data_sources` if you want to switch to another public source from data.gov.hk.

### Preconfigured RVD source used in this project

This project includes `configs/config_rvd_live.yaml`, preconfigured to use:

- Dataset page: `https://data.gov.hk/en-data/dataset/hk-rvd-tsinfo_rvd-property-market-statistics`
- Source file: `https://www.rvd.gov.hk/datagovhk/1.2M.csv` (Private Domestic - Average Prices by Class, Monthly)

Run with live data:

```bash
PYTHONPATH=src python3 scripts/run_pipeline.py --config configs/config_rvd_live.yaml --project-root .
```

Schema expected by this starter version:
- `transaction_date`
- `district`
- `saleable_area_sqft`
- `price_hkd`

If your dataset uses different names, either:
- Rename columns in a preprocessing step, or
- Update `schema` and feature names in `configs/config.yaml`.

## Suggested next improvements

- Add district-level macro indicators (income, transport, school proximity).
- Try gradient boosting models (e.g., XGBoost/LightGBM).
- Add rolling-window validation.
- Build a small Streamlit demo for project presentation.
