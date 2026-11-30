"""Generate synthetic motor sensor datasets for training and drift simulation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def generate_motor_telemetry(
    n_samples: int,
    start_date: str,
    seed: int,
    temp_shift: float = 0.0,
    vib_shift: float = 0.0,
    target_failure_rate: float = 0.05,
) -> pd.DataFrame:
    """Create a synthetic motor telemetry time series with a controlled failure rate.

    Args:
        n_samples: Number of hourly sensor observations to generate.
        start_date: ISO timestamp string for the first reading.
        seed: Random seed for reproducibility.
        temp_shift: Gradual temperature offset (°C) to simulate sensor/process drift.
        vib_shift: Gradual vibration offset (mm/s) to simulate sensor/process drift.
        target_failure_rate: Desired approximate proportion of failure events.

    Returns:
        DataFrame containing timestamp, sensor features, and binary failure label.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_date, periods=n_samples, freq="h")

    time_idx = np.arange(n_samples, dtype=np.float64)
    daily_cycle = np.sin(2.0 * np.pi * time_idx / 24.0)
    drift_ramp = np.linspace(0.2, 1.0, n_samples)

    temperature_c = (
        68.0
        + 4.5 * daily_cycle
        + rng.normal(loc=0.0, scale=3.2, size=n_samples)
        + temp_shift * drift_ramp
    )
    vibration_mm_s = np.clip(
        2.4
        + 0.35 * daily_cycle
        + rng.normal(loc=0.0, scale=0.55, size=n_samples)
        + vib_shift * drift_ramp,
        min=0.1,
        max=None,
    )
    current_a = np.clip(
        14.5
        + 1.2 * daily_cycle
        + 0.08 * (temperature_c - 68.0)
        + rng.normal(loc=0.0, scale=1.4, size=n_samples),
        min=1.0,
        max=None,
    )

    z_temp = (temperature_c - 68.0) / 3.5
    z_vib = (vibration_mm_s - 2.4) / 0.6
    z_curr = (current_a - 14.5) / 1.5

    risk_logit = -3.4 + 0.85 * z_temp + 1.15 * z_vib + 0.55 * z_curr
    probabilities = 1.0 / (1.0 + np.exp(-risk_logit))

    current_mean = float(np.mean(probabilities))
    if 0.0 < current_mean < 1.0:
        adj = np.log(target_failure_rate / (1.0 - target_failure_rate)) - np.log(
            current_mean / (1.0 - current_mean)
        )
        adj = float(np.clip(adj, -1.5, 1.5))
        probabilities = 1.0 / (1.0 + np.exp(-(risk_logit + adj)))

    failure = rng.binomial(n=1, p=probabilities, size=n_samples).astype(int)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_c": np.round(temperature_c, 3),
            "vibration_mm_s": np.round(vibration_mm_s, 3),
            "current_a": np.round(current_a, 3),
            "failure": failure,
        }
    )


def build_datasets(
    output_dir: Path,
    train_samples: int = 4000,
    test_samples: int = 1500,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Generate and save train.csv and test_production.csv to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = generate_motor_telemetry(
        n_samples=train_samples,
        start_date="2026-01-01 00:00:00",
        seed=seed,
        temp_shift=0.0,
        vib_shift=0.0,
        target_failure_rate=0.05,
    )

    test_start = pd.Timestamp("2026-01-01 00:00:00") + pd.Timedelta(hours=train_samples)
    test_df = generate_motor_telemetry(
        n_samples=test_samples,
        start_date=str(test_start),
        seed=seed + 101,
        temp_shift=5.5,
        vib_shift=0.85,
        target_failure_rate=0.05,
    )

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test_production.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved {train_path} ({len(train_df)} rows, failure rate: {train_df['failure'].mean():.2%})")
    print(f"Saved {test_path} ({len(test_df)} rows, failure rate: {test_df['failure'].mean():.2%})")
    print(
        "Test vs Train mean shift -> "
        f"temp: {test_df['temperature_c'].mean() - train_df['temperature_c'].mean():+.2f} °C, "
        f"vib: {test_df['vibration_mm_s'].mean() - train_df['vibration_mm_s'].mean():+.2f} mm/s"
    )

    return train_path, test_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for synthetic dataset generation."""
    parser = argparse.ArgumentParser(description="Generate synthetic motor sensor datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--train-samples", type=int, default=4000, help="Training row count")
    parser.add_argument("--test-samples", type=int, default=1500, help="Production test row count")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_datasets(
        output_dir=args.output_dir,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        seed=args.seed,
    )