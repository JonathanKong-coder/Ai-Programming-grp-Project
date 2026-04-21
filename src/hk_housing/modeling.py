from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


"""Train and compare regression models for the Hong Kong housing dataset.

This module keeps the evaluation process time-aware so the model is tested on
later records rather than a random split, which better reflects a forecasting
use case.
"""


def time_split(df: pd.DataFrame, test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the data chronologically to reduce look-ahead bias."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1.")

    split_index = int(len(df) * (1 - test_ratio))
    if split_index <= 0 or split_index >= len(df):
        raise ValueError("Not enough rows to perform a time-based train/test split.")

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def build_preprocessor(categorical_features: list[str], numeric_features: list[str]) -> ColumnTransformer:
    """Create the shared preprocessing steps used by every candidate model."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("numeric", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )


def candidate_estimators(random_state: int) -> dict[str, Any]:
    """Return the small model pool used for baseline comparison."""
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    }


def train_and_select_model(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[Pipeline, dict[str, dict[str, float]], pd.DataFrame]:
    """Train candidate models, evaluate them, and return the best pipeline.

    The function also returns a prediction table for the held-out test period so
    reporting can show actual-vs-predicted values and error summaries.
    """
    model_cfg = config["model"]
    target = model_cfg["target"]
    categorical_features = model_cfg["categorical_features"]
    numeric_features = model_cfg["numeric_features"]

    test_ratio = float(model_cfg.get("test_ratio", 0.2))
    train_df, test_df = time_split(df, test_ratio=test_ratio)
    X_train = train_df[categorical_features + numeric_features]
    y_train = train_df[target].to_numpy()
    X_test = test_df[categorical_features + numeric_features]
    y_test = test_df[target].to_numpy()

    preprocessor = build_preprocessor(categorical_features, numeric_features)
    estimators = candidate_estimators(config["random_state"])

    metrics: dict[str, dict[str, float]] = {}
    best_name = ""
    best_model: Pipeline | None = None
    best_rmse = np.inf
    best_pred: np.ndarray | None = None

    for model_name in model_cfg["candidate_models"]:
        # Each candidate gets the same preprocessing so the comparison is fair.
        estimator = estimators[model_name]
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("estimator", estimator)]
        )
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)

        model_metrics = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(root_mean_squared_error(y_test, pred)),
            "mape": float(mean_absolute_percentage_error(y_test, pred)),
        }
        metrics[model_name] = model_metrics

        # RMSE is used as the selection criterion because it penalizes large pricing errors.
        if model_metrics["rmse"] < best_rmse:
            best_rmse = model_metrics["rmse"]
            best_name = model_name
            best_model = pipeline
            best_pred = pred

    if best_model is None or best_pred is None:
        raise RuntimeError("No model was trained. Check config.model.candidate_models.")

    metrics["selected_model"] = {"name": best_name, "rmse": best_rmse}
    date_col = config["schema"]["date_col"]
    # Keep a compact prediction table for the report and error analysis.
    predictions_df = test_df[[date_col, "district", "property_type", "saleable_area_sqft"]].copy()
    predictions_df = predictions_df.rename(columns={date_col: "transaction_date"})
    predictions_df["actual_price_hkd"] = y_test
    predictions_df["predicted_price_hkd"] = best_pred
    predictions_df["abs_error_hkd"] = (predictions_df["actual_price_hkd"] - predictions_df["predicted_price_hkd"]).abs()
    predictions_df["abs_percentage_error"] = predictions_df["abs_error_hkd"] / predictions_df["actual_price_hkd"]

    return best_model, metrics, predictions_df.reset_index(drop=True)

