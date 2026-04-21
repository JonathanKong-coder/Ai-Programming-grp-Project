from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


"""Build the model-ready feature table from raw housing records.

The key job here is to keep the transformations simple, transparent, and
repeatable: validate the expected schema, add time-based features, and derive
price features used by the regression models.
"""


def _require_columns(frame: pd.DataFrame, required_columns: list[str], context: str) -> None:
    """Raise a clear error when the expected columns are missing."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def add_temporal_features(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Extract year and month so the model can learn seasonal and trend effects."""
    prepared = frame.copy()
    prepared[date_col] = pd.to_datetime(prepared[date_col], errors="coerce")
    if prepared[date_col].isna().any():
        raise ValueError(f"Column {date_col} contains invalid dates.")

    # Year captures long-run price movement, while month captures recurring seasonality.
    prepared["transaction_year"] = prepared[date_col].dt.year
    prepared["transaction_month"] = prepared[date_col].dt.month
    return prepared


def prepare_future_prediction_frame(raw_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Validate and prepare input rows for future-year prediction.

    This keeps the inference path aligned with the training path so the saved
    model receives the same feature columns it was trained on.
    """
    schema = config["schema"]
    date_col = schema["date_col"]
    area_col = schema["area_col"]

    _require_columns(raw_df, [date_col, "district", "property_type", area_col], "Future prediction input")

    df = raw_df.copy()
    df = add_temporal_features(df, date_col)
    df[area_col] = pd.to_numeric(df[area_col], errors="coerce")
    if df[area_col].isna().any() or (df[area_col] <= 0).any():
        raise ValueError(f"Column {area_col} must contain positive numeric values.")

    return df.sort_values(by=date_col).reset_index(drop=True)


def build_features(raw_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Clean the raw dataset and derive model features.

    The output is intentionally kept compact: only the fields that help the
    model explain price differences are retained, and the records are sorted in
    time order so the train/test split stays chronological.
    """
    schema = config["schema"]
    date_col = schema["date_col"]
    area_col = schema["area_col"]
    price_col = schema["price_col"]

    _require_columns(raw_df, [date_col, area_col, price_col], "Training data")
    df = raw_df.copy()
    df = add_temporal_features(df, date_col)
    df = df.dropna(subset=[date_col, area_col, price_col])

    df[area_col] = pd.to_numeric(df[area_col], errors="coerce")
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    # Only keep valid positive measurements to avoid dividing by zero or training on invalid rows.
    df = df[(df[area_col] > 0) & (df[price_col] > 0)]
    # Price per square foot gives a normalized view of value across different unit sizes.
    df["price_per_sqft"] = df[price_col] / df[area_col]
    # Log pricing helps the regressor handle large HKD values more smoothly.
    df["log_price_hkd"] = np.log1p(df[price_col])

    # Keep records in chronological order for time-based split.
    return df.sort_values(by=date_col).reset_index(drop=True)

