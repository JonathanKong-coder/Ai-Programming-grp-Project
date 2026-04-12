from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from hk_housing.features import build_features, prepare_future_prediction_frame


@pytest.fixture()
def sample_config() -> dict[str, Any]:
    return {
        "schema": {
            "date_col": "transaction_date",
            "area_col": "saleable_area_sqft",
            "price_col": "price_hkd",
        }
    }


def test_prepare_future_prediction_frame_validates_and_adds_temporal_features(sample_config: dict[str, Any]) -> None:
    raw_df = pd.DataFrame(
        {
            "transaction_date": ["2025-01-01"],
            "district": ["Hong Kong"],
            "property_type": ["Private Domestic"],
            "saleable_area_sqft": [500],
        }
    )

    prepared = prepare_future_prediction_frame(raw_df, sample_config)

    assert prepared.loc[0, "transaction_year"] == 2025
    assert prepared.loc[0, "transaction_month"] == 1


def test_build_features_rejects_missing_required_columns(sample_config: dict[str, Any]) -> None:
    raw_df = pd.DataFrame({"transaction_date": ["2025-01-01"], "price_hkd": [1000000]})

    with pytest.raises(ValueError, match="Training data is missing required columns"):
        build_features(raw_df, sample_config)

