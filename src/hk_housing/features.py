from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_features(raw_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Clean the raw dataset and derive model features."""
    schema = config["schema"]
    date_col = schema["date_col"]
    area_col = schema["area_col"]
    price_col = schema["price_col"]

    df = raw_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, area_col, price_col])

    df[area_col] = pd.to_numeric(df[area_col], errors="coerce")
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df[(df[area_col] > 0) & (df[price_col] > 0)]

    df["transaction_year"] = df[date_col].dt.year
    df["transaction_month"] = df[date_col].dt.month
    df["price_per_sqft"] = df[price_col] / df[area_col]
    df["log_price_hkd"] = np.log1p(df[price_col])

    # Keep records in chronological order for time-based split.
    return df.sort_values(by=date_col).reset_index(drop=True)

