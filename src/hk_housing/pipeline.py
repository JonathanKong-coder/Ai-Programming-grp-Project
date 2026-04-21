from __future__ import annotations

from pathlib import Path

import joblib

from hk_housing.config import load_config, resolve_path
from hk_housing.features import build_features
from hk_housing.ingestion import ingest_data
from hk_housing.modeling import train_and_select_model
from hk_housing.reporting import (
    write_metrics_json,
    write_metrics_report,
    write_predictions_csv,
    write_scatter_plots,
)


"""Run the full housing-price workflow from ingestion to reporting.

This module stitches together the project stages in a single, reproducible
pipeline so the same process can be reused for local runs, testing, and report
generation.
"""


def run_pipeline(config_path: str | Path, project_root: str | Path) -> dict:
    """Execute the full pipeline and return the generated artifact paths."""
    project_root = Path(project_root).resolve()
    config = load_config(config_path)

    # 1) Load the configured public data sources and prepare training features.
    raw_df = ingest_data(config, project_root)
    feature_df = build_features(raw_df, config)

    paths = config["paths"]
    processed_data_dir = resolve_path(project_root, paths["processed_data_dir"])
    model_dir = resolve_path(project_root, paths["model_dir"])
    report_dir = resolve_path(project_root, paths["report_dir"])

    processed_data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    processed_dataset_path = processed_data_dir / "training_table.csv"
    feature_df.to_csv(processed_dataset_path, index=False)

    # 2) Train, evaluate, and keep the best-performing model.
    model, metrics, predictions_df = train_and_select_model(feature_df, config)

    # 3) Persist the model and create the plots/reports that the submission uses.
    model_path = model_dir / "best_model.joblib"
    metrics_json_path = report_dir / "metrics.json"
    metrics_report_path = report_dir / "metrics.md"
    predictions_csv_path = report_dir / "predictions.csv"
    analysis_plots = write_scatter_plots(report_dir, feature_df)
    predictions_csv = write_predictions_csv(predictions_csv_path, predictions_df)

    joblib.dump(model, model_path)
    write_metrics_json(metrics_json_path, metrics)
    write_metrics_report(
        metrics_report_path,
        metrics,
        analysis_plots=analysis_plots,
        predictions_path=predictions_csv,
        predictions_preview=predictions_df.head(10),
    )

    return {
        "processed_dataset": str(processed_dataset_path),
        "model_path": str(model_path),
        "metrics_json": str(metrics_json_path),
        "metrics_md": str(metrics_report_path),
        "predictions_csv": str(predictions_csv_path),
        "selected_model": metrics.get("selected_model", {}).get("name"),
        "analysis_plots": analysis_plots,
    }

