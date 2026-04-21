from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


"""Create the visual and written outputs for the housing-price project.

The report layer turns model results into submission-friendly artifacts such as
scatter plots, metrics summaries, and an easy-to-read markdown report.
"""


PLOT_TITLES = {
    "scatter_area_vs_price": "Saleable Area vs Price",
    "scatter_time_vs_price": "Time vs Price",
}


def _district_error_summary(predictions_df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """Summarize model error by district so weaker areas are easy to spot."""
    summary = (
        predictions_df.groupby("district", as_index=False)
        .agg(
            observations=("district", "size"),
            mae_hkd=("abs_error_hkd", "mean"),
            mape_pct=("abs_percentage_error", "mean"),
        )
        .sort_values(by="mae_hkd", ascending=False)
        .head(limit)
    )
    return summary


def write_scatter_plots(report_dir: Path, feature_df: pd.DataFrame) -> dict[str, str]:
    """Generate the scatter graphs used in the exploratory analysis section."""
    report_dir.mkdir(parents=True, exist_ok=True)

    # Area vs price shows the size/price relationship expected in housing markets.
    area_price_path = report_dir / "scatter_area_vs_price.png"
    plt.figure(figsize=(8, 5))
    plt.scatter(
        feature_df["saleable_area_sqft"],
        feature_df["price_hkd"],
        alpha=0.45,
        s=18,
    )
    plt.xlabel("Saleable Area (sq ft)")
    plt.ylabel("Price (HKD)")
    plt.title("Saleable Area vs Price")
    plt.tight_layout()
    plt.savefig(area_price_path, dpi=140)
    plt.close()

    # Time vs price helps show whether prices trend upward or downward over time.
    month_trend_path = report_dir / "scatter_time_vs_price.png"
    plt.figure(figsize=(8, 5))
    plt.scatter(
        feature_df["transaction_year"] + (feature_df["transaction_month"] - 1) / 12,
        feature_df["price_hkd"],
        alpha=0.45,
        s=18,
    )
    plt.xlabel("Time (year)")
    plt.ylabel("Price (HKD)")
    plt.title("Time vs Price")
    plt.tight_layout()
    plt.savefig(month_trend_path, dpi=140)
    plt.close()

    return {
        "scatter_area_vs_price": str(area_price_path),
        "scatter_time_vs_price": str(month_trend_path),
    }


def write_metrics_report(
    report_path: Path,
    metrics: dict[str, Any],
    analysis_plots: dict[str, str] | None = None,
    predictions_path: str | None = None,
    predictions_preview: pd.DataFrame | None = None,
) -> None:
    """Write a markdown report that explains the model results and analysis."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Hong Kong Housing Price Prediction Report", ""]

    lines.extend(
        [
            "## What this report means",
            "- The model learns historical relationships between area, district, month, and selling price.",
            "- Lower MAE/RMSE indicates better prediction quality.",
            "- Prediction samples below compare actual prices with model outputs on the test period.",
            "",
        ]
    )

    lines.append("## Model performance")
    lines.append("")
    selected = metrics.get("selected_model", {})
    if selected:
        lines.append(f"Selected model: `{selected.get('name', 'unknown')}`")
        lines.append("")

    lines.append("| Model | MAE | RMSE | MAPE |")
    lines.append("|---|---:|---:|---:|")

    for model_name, model_metrics in metrics.items():
        if model_name == "selected_model":
            continue
        lines.append(
            f"| {model_name} | {model_metrics['mae']:.2f} | {model_metrics['rmse']:.2f} | {model_metrics['mape']:.4f} |"
        )

    lines.append("")

    for model_name, model_metrics in metrics.items():
        if model_name == "selected_model":
            continue
        lines.append(f"## {model_name}")
        lines.append(f"- MAE: {model_metrics['mae']:.2f}")
        lines.append(f"- RMSE: {model_metrics['rmse']:.2f}")
        lines.append(f"- MAPE: {model_metrics['mape']:.4f}")
        lines.append("")

    if analysis_plots:
        lines.append("## Scatter Analysis Outputs")
        lines.append("These scatter diagrams summarize key relationships in the dataset.")
        lines.append("")
        for plot_name, plot_path in analysis_plots.items():
            plot_file = Path(plot_path).name
            lines.append(f"### {PLOT_TITLES.get(plot_name, plot_name)}")
            lines.append(f"- File: `{plot_file}`")
            lines.append(f"![{plot_name}]({plot_file})")
            lines.append("")
        lines.append("")

    lines.append("## How to predict prices for future years")
    # Keep the end-user instructions short so the report works as a submission handout.
    lines.append("1. Train the model with the latest data:")
    lines.append("   `PYTHONPATH=src python scripts/run_pipeline.py --config configs/config_rvd_live.yaml --project-root .`")
    lines.append("2. Prepare a CSV (for example: `data/processed/future_inputs.csv`) with these columns:")
    lines.append("   `transaction_date,district,property_type,saleable_area_sqft`")
    lines.append("3. Run future prediction:")
    lines.append("   `PYTHONPATH=src python scripts/predict_future.py --input-csv data/processed/future_inputs.csv --project-root . --output-csv reports/future_predictions.csv`")
    lines.append("4. Open `reports/future_predictions.csv` to review predicted prices.")
    lines.append("")

    if predictions_path:
        lines.append("## Prediction outputs")
        lines.append(f"- Full prediction table (CSV): `{Path(predictions_path).name}`")
        lines.append("")

    if predictions_preview is not None and not predictions_preview.empty:
        district_summary = _district_error_summary(predictions_preview)

        preview = predictions_preview.copy()
        preview["actual_price_hkd"] = preview["actual_price_hkd"].round(0)
        preview["predicted_price_hkd"] = preview["predicted_price_hkd"].round(0)
        preview["abs_error_hkd"] = preview["abs_error_hkd"].round(0)
        preview["abs_percentage_error"] = (preview["abs_percentage_error"] * 100).round(2)

        lines.append("## Prediction sample (test data)")
        lines.append("| Date | District | Actual (HKD) | Predicted (HKD) | Absolute Error (HKD) | Error % |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for row in preview.itertuples(index=False):
            lines.append(
                "| "
                f"{pd.to_datetime(row.transaction_date).date()} | "
                f"{row.district} | "
                f"{int(row.actual_price_hkd):,} | "
                f"{int(row.predicted_price_hkd):,} | "
                f"{int(row.abs_error_hkd):,} | "
                f"{row.abs_percentage_error:.2f}% |"
            )
        lines.append("")

        lines.append("## Error by district")
        lines.append("This helps show where the model performs better or worse across locations.")
        lines.append("")
        lines.append("| District | Observations | Mean Abs Error (HKD) | Mean Error % |")
        lines.append("|---|---:|---:|---:|")
        for row in district_summary.itertuples(index=False):
            lines.append(
                f"| {row.district} | {int(row.observations)} | {row.mae_hkd:,.2f} | {row.mape_pct * 100:.2f}% |"
            )
        lines.append("")

    lines.append("## Limitations and next steps")
    lines.append("- The current model uses public data features only, so it cannot directly capture policy changes, interest rates, or district-level supply shocks.")
    lines.append("- Predictions are strongest when future records are similar to the historical training data.")
    lines.append("- Next steps could include more public datasets, rolling validation, and district trend features.")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_metrics_json(output_path: Path, metrics: dict[str, Any]) -> None:
    """Persist model metrics in machine-readable JSON format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def write_predictions_csv(output_path: Path, predictions_df: pd.DataFrame) -> str:
    """Persist the held-out prediction table for later inspection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_path, index=False)
    return str(output_path)


