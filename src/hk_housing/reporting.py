from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_scatter_plots(report_dir: Path, feature_df: pd.DataFrame) -> dict[str, str]:
    """Generate scatter graphs for exploratory analysis."""
    report_dir.mkdir(parents=True, exist_ok=True)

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
        for plot_name, plot_path in analysis_plots.items():
            lines.append(f"- {plot_name}: `{plot_path}`")
        lines.append("")

    if predictions_path:
        lines.append("## Prediction outputs")
        lines.append(f"- Full prediction table (CSV): `{predictions_path}`")
        lines.append("")

    if predictions_preview is not None and not predictions_preview.empty:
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

    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_metrics_json(output_path: Path, metrics: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def write_predictions_csv(output_path: Path, predictions_df: pd.DataFrame) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_path, index=False)
    return str(output_path)


