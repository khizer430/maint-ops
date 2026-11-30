"""Generate an Evidently data drift HTML report and compute column-level drift metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

FEATURE_COLUMNS: List[str] = ["temperature_c", "vibration_mm_s", "current_a"]


def compute_psi(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current series.

    Args:
        reference: Baseline (training) numeric feature series.
        current: Production/test numeric feature series.
        n_bins: Number of quantile bins derived from reference data.
        eps: Small constant to prevent division by zero or log(0).

    Returns:
        Non-negative PSI score.
    """
    ref_clean = reference.dropna().to_numpy(dtype=np.float64)
    cur_clean = current.dropna().to_numpy(dtype=np.float64)

    if ref_clean.size == 0 or cur_clean.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    bin_edges = np.percentile(ref_clean, quantiles)
    bin_edges = np.unique(bin_edges)

    if bin_edges.size < 2:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_clean, bins=bin_edges)

    ref_props = np.clip(ref_counts / max(ref_clean.size, 1), eps, None)
    cur_props = np.clip(cur_counts / max(cur_clean.size, 1), eps, None)

    psi_values = (cur_props - ref_props) * np.log(cur_props / ref_props)
    return float(np.sum(psi_values))


def compute_column_drift_summary(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: List[str],
) -> Dict[str, Dict[str, float]]:
    """Compute Wasserstein distance and PSI for each feature column.

    Args:
        reference_df: Reference dataset DataFrame.
        current_df: Current/production dataset DataFrame.
        columns: Feature column names to evaluate.

    Returns:
        Nested dictionary mapping column name to metric values.
    """
    summary: Dict[str, Dict[str, float]] = {}
    for col in columns:
        ref_series = reference_df[col].astype(np.float64)
        cur_series = current_df[col].astype(np.float64)

        w_dist = float(wasserstein_distance(ref_series.dropna(), cur_series.dropna()))
        psi_val = compute_psi(ref_series, cur_series)

        summary[col] = {
            "ref_mean": float(ref_series.mean()),
            "cur_mean": float(cur_series.mean()),
            "mean_delta": float(cur_series.mean() - ref_series.mean()),
            "wasserstein_distance": w_dist,
            "psi": psi_val,
        }
    return summary


def build_and_save_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html: Path,
    columns: List[str],
) -> None:
    """Build an Evidently Data Drift report and save it as an HTML file.

    Args:
        reference_df: Reference dataset containing feature columns.
        current_df: Current dataset containing feature columns.
        output_html: Destination HTML file path.
        columns: Feature columns to include in the drift report.
    """
    output_html.parent.mkdir(parents=True, exist_ok=True)
    ref_features = reference_df[columns].copy()
    cur_features = current_df[columns].copy()

    try:
        # Evidently >= 0.7 API
        from evidently import DataDefinition, Dataset, Report
        from evidently.metrics import ValueDrift
        from evidently.presets import DataDriftPreset

        definition = DataDefinition(numerical_columns=columns)
        ref_dataset = Dataset.from_pandas(ref_features, data_definition=definition)
        cur_dataset = Dataset.from_pandas(cur_features, data_definition=definition)

        metrics = [
            DataDriftPreset(
                num_method="wasserstein",
                num_threshold=0.1,
            )
        ]
        for col in columns:
            metrics.append(ValueDrift(column=col, method="psi", threshold=0.2))

        report = Report(metrics=metrics)
        snapshot = report.run(current_data=cur_dataset, reference_data=ref_dataset)
        snapshot.save_html(str(output_html))
    except (ImportError, AttributeError):
        # Fallback for Evidently 0.4.x API
        from evidently.metric_preset import DataDriftPreset
        from evidently.metrics import ColumnDriftMetric
        from evidently.report import Report

        metrics_legacy = [DataDriftPreset()]
        for col in columns:
            metrics_legacy.append(ColumnDriftMetric(column_name=col, stattest="wasserstein"))
            metrics_legacy.append(ColumnDriftMetric(column_name=col, stattest="psi"))

        report_legacy = Report(metrics=metrics_legacy)
        report_legacy.run(reference_data=ref_features, current_data=cur_features)
        report_legacy.save_html(str(output_html))


def run_drift_monitoring(
    reference_path: Path,
    current_path: Path,
    output_html: Path,
) -> Dict[str, Dict[str, float]]:
    """Load datasets, compute drift metrics, and write the Evidently HTML report.

    Args:
        reference_path: Path to reference CSV (e.g., data/train.csv).
        current_path: Path to current CSV (e.g., data/test_production.csv).
        output_html: Output path for the HTML drift report.

    Returns:
        Dictionary of column-level drift statistics.
    """
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference dataset not found: {reference_path}")
    if not current_path.exists():
        raise FileNotFoundError(f"Current dataset not found: {current_path}")

    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)

    missing_ref = set(FEATURE_COLUMNS) - set(ref_df.columns)
    missing_cur = set(FEATURE_COLUMNS) - set(cur_df.columns)
    if missing_ref or missing_cur:
        raise ValueError(
            f"Missing feature columns. Reference missing: {sorted(missing_ref)}, "
            f"Current missing: {sorted(missing_cur)}"
        )

    summary = compute_column_drift_summary(ref_df, cur_df, FEATURE_COLUMNS)
    build_and_save_evidently_report(ref_df, cur_df, output_html, FEATURE_COLUMNS)

    print("Column-Level Drift Summary (Reference vs. Production Test):")
    for col, stats in summary.items():
        print(
            f"  - {col}: ref_mean={stats['ref_mean']:.3f}, cur_mean={stats['cur_mean']:.3f} "
            f"(delta={stats['mean_delta']:+.3f}), "
            f"wasserstein={stats['wasserstein_distance']:.4f}, psi={stats['psi']:.4f}"
        )
    print(f"\nSaved Evidently drift report to: {output_html}")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for data drift monitoring."""
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Generate data drift report using Evidently.")
    parser.add_argument(
        "--reference-data",
        type=Path,
        default=project_root / "data" / "train.csv",
        help="Path to reference CSV",
    )
    parser.add_argument(
        "--current-data",
        type=Path,
        default=project_root / "data" / "test_production.csv",
        help="Path to current/production CSV",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=project_root / "data" / "drift_report.html",
        help="Path to output HTML report",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_drift_monitoring(
        reference_path=args.reference_data,
        current_path=args.current_data,
        output_html=args.output_html,
    )