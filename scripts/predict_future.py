from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from hk_housing.config import load_config
from hk_housing.features import prepare_future_prediction_frame


"""Load the trained model and generate price predictions for future inputs."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Hong Kong housing prices for future dates using trained model"
    )
    parser.add_argument(
        "--input-csv",
        required=True,
        help="Path to CSV with transaction_date,district,property_type,saleable_area_sqft",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root directory",
    )
    parser.add_argument(
        "--model-path",
        default="models/best_model.joblib",
        help="Path to trained model file (relative to project root unless absolute)",
    )
    parser.add_argument(
        "--output-csv",
        default="reports/future_predictions.csv",
        help="Output CSV path for predictions (relative to project root unless absolute)",
    )
    return parser.parse_args()


def _resolve(project_root: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    config = load_config(project_root / "configs" / "config.yaml")
    model_path = _resolve(project_root, args.model_path)
    output_path = _resolve(project_root, args.output_csv)

    df = pd.read_csv(args.input_csv)
    # Reuse the same validation and feature preparation logic as training.
    df = prepare_future_prediction_frame(df, config)

    model = joblib.load(model_path)
    # The trained model expects the same feature columns that were used during fitting.
    prediction_features = [
        "district",
        "property_type",
        "saleable_area_sqft",
        "transaction_year",
        "transaction_month",
    ]
    df["predicted_price_hkd"] = model.predict(df[prediction_features])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved future predictions to: {output_path}")


if __name__ == "__main__":
    main()

