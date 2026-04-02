# Project Scope

## Goal
Predict Hong Kong residential housing transaction prices using public datasets from data.gov.hk.

## MVP Target
- Predict transaction `price_hkd` from transaction-level records.
- Primary validation metrics: MAE and RMSE.
- Use chronological train/test split to reflect real forecasting conditions.

## Data Strategy
- Start with one transaction dataset from data.gov.hk.
- Optionally enrich with external district-level indicators from additional public datasets.
- Keep schema harmonized to:
  - `transaction_date`
  - `district`
  - `saleable_area_sqft`
  - `price_hkd`

## Modeling Strategy
- Baseline: `LinearRegression`
- Non-linear benchmark: `RandomForestRegressor`
- Model selection by lowest test RMSE.

## Deliverables
- Reproducible pipeline code.
- Trained model artifact (`models/best_model.joblib`).
- Metrics in machine-readable and markdown report format.
- Team-friendly README and milestone plan.

