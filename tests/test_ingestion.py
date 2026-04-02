from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hk_housing.ingestion import DataIngestionError, ingest_data, _transform_rvd_private_domestic_monthly_prices


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


def test_ingestion_requires_data_sources(tmp_path: Path) -> None:
    with pytest.raises(DataIngestionError, match="No data sources configured"):
        ingest_data(config={"data_sources": []}, project_root=tmp_path)


def test_ingestion_loads_from_configured_url(monkeypatch: Any, tmp_path: Path) -> None:
    csv_text = "transaction_date,district,property_type,saleable_area_sqft,price_hkd\n2024-01-01,Hong Kong,Private Domestic,320,5000000\n"

    def _fake_get(url: str, timeout: int, verify: bool) -> _FakeResponse:
        return _FakeResponse(csv_text)

    monkeypatch.setattr("hk_housing.ingestion.requests.get", _fake_get)
    config = {
        "data_sources": [
            {
                "name": "main",
                "url": "https://www.data.gov.hk/mock.csv",
                "required_columns": [
                    "transaction_date",
                    "district",
                    "saleable_area_sqft",
                    "price_hkd",
                ],
            }
        ]
    }

    df = ingest_data(config=config, project_root=tmp_path)

    assert not df.empty
    assert {"transaction_date", "district", "saleable_area_sqft", "price_hkd"}.issubset(
        df.columns
    )


def test_transform_rvd_monthly_prices_to_canonical_rows() -> None:
    source_df = pd.DataFrame(
        {
            "Month": ["Jan-24", "Feb-24"],
            "Class A Hong Kong": [100000, 101000],
            "Class A Kowloon": [90000, 90500],
            "Class A New Territories": [80000, 81000],
            "Class B Hong Kong": [120000, 121000],
            "Class B Kowloon": [100000, 100500],
            "Class B New Territories": [88000, 89000],
        }
    )

    transformed = _transform_rvd_private_domestic_monthly_prices(source_df)

    assert not transformed.empty
    assert set(["transaction_date", "district", "property_type", "saleable_area_sqft", "price_hkd"]).issubset(
        transformed.columns
    )
    assert transformed["district"].isin(["Hong Kong", "Kowloon", "New Territories"]).all()


