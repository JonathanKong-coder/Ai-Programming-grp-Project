from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests


"""Ingest public Hong Kong housing datasets and normalize them for training.

The project is built around data.gov.hk sources, so this module focuses on
loading remote CSV data and reshaping any source-specific tables into the
common schema used by the feature and modeling stages.
"""


class DataIngestionError(RuntimeError):
    """Raised when no valid source data can be loaded."""


def _transform_rvd_private_domestic_monthly_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert the wide RVD monthly class table into canonical training rows.

    The RVD dataset publishes private domestic prices by property class and
    broad region in a wide table. For modeling, we turn those columns into one
    record per month/class/region pair and estimate a saleable-area proxy from
    the class label so the rows match the project training schema.
    """
    class_area_sqm = {
        "A": 30.0,
        "B": 55.0,
        "C": 85.0,
        "D": 130.0,
        "E": 180.0,
    }

    value_cols = [
        col
        for col in frame.columns
        if col.startswith("Class ")
        and col.count(" ") >= 2
        and "Remarks" not in col
        and ("Hong Kong" in col or "Kowloon" in col or "New Territories" in col)
    ]
    long_df = frame[["Month", *value_cols]].melt(
        id_vars=["Month"],
        var_name="class_region",
        value_name="price_per_sqm_hkd",
    )

    parsed = long_df["class_region"].str.extract(
        r"Class\s+([A-E])\s+(Hong Kong|Kowloon|New Territories)"
    )
    long_df["class_letter"] = parsed[0]
    long_df["district"] = parsed[1]
    long_df["price_per_sqm_hkd"] = pd.to_numeric(
        long_df["price_per_sqm_hkd"], errors="coerce"
    )
    long_df = long_df.dropna(subset=["class_letter", "district", "price_per_sqm_hkd"])

    # Use a representative area per class so monthly price-per-sqm values can
    # be converted into an approximate transaction price for modeling.
    long_df["area_sqm_proxy"] = long_df["class_letter"].map(class_area_sqm)
    long_df["saleable_area_sqft"] = long_df["area_sqm_proxy"] * 10.7639
    long_df["transaction_date"] = pd.to_datetime(long_df["Month"], format="%b-%y")
    long_df["price_hkd"] = long_df["price_per_sqm_hkd"] * long_df["area_sqm_proxy"]
    long_df["property_type"] = "Private Domestic"

    return long_df[
        [
            "transaction_date",
            "district",
            "property_type",
            "saleable_area_sqft",
            "price_hkd",
        ]
    ].reset_index(drop=True)


def _load_from_url(
    url: str,
    timeout_seconds: int = 60,
    verify_ssl: bool = True,
    header_row: int | None = None,
) -> pd.DataFrame:
    """Download a CSV file from a URL and parse it into a DataFrame."""
    response = requests.get(url, timeout=timeout_seconds, verify=verify_ssl)
    response.raise_for_status()
    if header_row is None:
        return pd.read_csv(StringIO(response.text))
    return pd.read_csv(StringIO(response.text), header=header_row)


def ingest_data(config: dict[str, Any], project_root: Path) -> pd.DataFrame:
    """Load and normalize all configured public data sources.

    Each source can optionally declare a source_type so the loader knows when a
    dataset needs custom reshaping before it can be concatenated with the rest
    of the training data.
    """
    data_sources = config.get("data_sources", [])
    if not data_sources:
        raise DataIngestionError(
            "No data sources configured. Provide at least one data.gov.hk dataset source under data_sources."
        )

    frames: list[pd.DataFrame] = []
    for source in data_sources:
        parse_options = source.get("parse_options", {})
        if "url" not in source:
            raise DataIngestionError("Each data source must include a url field.")
        frame = _load_from_url(
            source["url"],
            timeout_seconds=source.get("timeout_seconds", 60),
            verify_ssl=source.get("verify_ssl", True),
            header_row=parse_options.get("header_row"),
        )
        source_type = source.get("source_type")
        if source_type == "rvd_private_domestic_prices_monthly":
            # This dataset is published in a different shape from the rest of the
            # sources, so normalize it before enforcing the shared schema.
            frame = _transform_rvd_private_domestic_monthly_prices(frame)

        required_columns = source.get("required_columns", [])
        missing_cols = [col for col in required_columns if col not in frame.columns]
        if missing_cols:
            raise DataIngestionError(
                f"Source {source.get('name', source['url'])} is missing columns: {missing_cols}"
            )
        frames.append(frame)

    if not frames:
        raise DataIngestionError("No data loaded from configured data sources.")

    return pd.concat(frames, ignore_index=True)

