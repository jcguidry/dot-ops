"""
DOT Bureau of Transportation Statistics - Airline On-Time Performance Metrics

This module fetches and processes airline operational performance data from the DOT BTS.
Data source: https://www.transtats.bts.gov/ONTIME/

Metrics:
- D0: Departure On-Time (% departing within 0 minutes of scheduled time)
- A14: Arrival within 14 minutes (% arriving within 14 min of scheduled time)
- CF: Cancellation Factor (% of flights cancelled)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import requests
import io


# American Airlines carrier code
CARRIER_CODE = "AA"

# BTS data typically has a 2-month reporting lag
REPORTING_LAG_DAYS = 60


def fetch_dot_metrics_from_csv(csv_path: str) -> pd.DataFrame:
    """
    Load DOT on-time performance data from a downloaded CSV file.

    To download data:
    1. Go to https://www.transtats.bts.gov/DL_SelectFields.aspx?Table_ID=236
    2. Select time period and fields
    3. Filter by carrier AA (American Airlines)
    4. Download CSV

    Args:
        csv_path: Path to downloaded CSV file

    Returns:
        DataFrame with daily aggregated metrics
    """
    df = pd.read_csv(csv_path)
    return _process_raw_dot_data(df)


def _process_raw_dot_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process raw DOT flight-level data into daily aggregated metrics.

    Expected columns from BTS data:
    - FL_DATE: Flight date
    - OP_CARRIER: Operating carrier code
    - DEP_DELAY: Departure delay in minutes
    - ARR_DELAY: Arrival delay in minutes
    - CANCELLED: 1 if cancelled, 0 otherwise
    """
    # Filter for American Airlines
    if 'OP_CARRIER' in df.columns:
        df = df[df['OP_CARRIER'] == CARRIER_CODE].copy()
    elif 'CARRIER' in df.columns:
        df = df[df['CARRIER'] == CARRIER_CODE].copy()

    # Parse date
    date_col = 'FL_DATE' if 'FL_DATE' in df.columns else 'FlightDate'
    df['date'] = pd.to_datetime(df[date_col])

    # Calculate daily metrics
    daily = df.groupby('date').agg({
        'DEP_DELAY': lambda x: (x <= 0).mean() * 100 if 'DEP_DELAY' in df.columns else np.nan,
        'ARR_DELAY': lambda x: (x <= 14).mean() * 100 if 'ARR_DELAY' in df.columns else np.nan,
        'CANCELLED': lambda x: x.mean() * 100 if 'CANCELLED' in df.columns else np.nan
    }).reset_index()

    daily.columns = ['date', 'D0', 'A14', 'CF']
    return daily


def generate_sample_dot_metrics(
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31",
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic sample DOT metrics based on historical patterns.

    This simulates realistic airline operational data with:
    - Seasonal patterns (worse performance in summer/winter holidays)
    - Weekly patterns (weekend vs weekday differences)
    - Random noise
    - Correlation between metrics

    Based on typical American Airlines performance:
    - D0 (On-time departure): ~70-80%
    - A14 (Arrival within 14 min): ~75-85%
    - CF (Cancellation rate): ~1-4%

    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        seed: Random seed for reproducibility

    Returns:
        DataFrame with columns: date, D0, A14, CF
    """
    np.random.seed(seed)

    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)

    # Base values (typical AA performance)
    base_d0 = 75.0   # On-time departure rate
    base_a14 = 80.0  # Arrival within 14 min
    base_cf = 2.0    # Cancellation rate

    # Create seasonal pattern (worse in summer/winter)
    day_of_year = dates.dayofyear
    seasonal = 5 * np.sin(2 * np.pi * day_of_year / 365 - np.pi/2)  # Peak difficulty in summer
    winter_holiday = ((day_of_year >= 355) | (day_of_year <= 5)).astype(float) * 8  # Holiday chaos

    # Weekly pattern (slightly better on weekends with less flights)
    day_of_week = dates.dayofweek
    weekend_boost = ((day_of_week == 5) | (day_of_week == 6)).astype(float) * 3

    # Add correlated random noise
    noise_base = np.random.randn(n_days)
    noise_d0 = noise_base + 0.5 * np.random.randn(n_days)
    noise_a14 = noise_base + 0.5 * np.random.randn(n_days)
    noise_cf = -noise_base * 0.5 + 0.3 * np.random.randn(n_days)  # Inverse correlation

    # Calculate metrics
    d0 = base_d0 - seasonal - winter_holiday + weekend_boost + noise_d0 * 3
    a14 = base_a14 - seasonal * 0.8 - winter_holiday * 0.8 + weekend_boost + noise_a14 * 3
    cf = base_cf + seasonal * 0.2 + winter_holiday * 0.5 - weekend_boost * 0.1 + noise_cf * 0.5

    # Clip to realistic ranges
    d0 = np.clip(d0, 55, 95)
    a14 = np.clip(a14, 60, 95)
    cf = np.clip(cf, 0.1, 10)

    # Ensure A14 >= D0 (can't arrive on time if you didn't depart)
    a14 = np.maximum(a14, d0 - 5)

    df = pd.DataFrame({
        'date': dates,
        'D0': d0,
        'A14': a14,
        'CF': cf
    })

    return df


def fetch_dot_metrics(
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31",
    csv_path: Optional[str] = None,
    use_sample: bool = True
) -> pd.DataFrame:
    """
    Main function to fetch DOT metrics for American Airlines.

    Args:
        start_date: Start date for data
        end_date: End date for data
        csv_path: Path to downloaded BTS CSV (if available)
        use_sample: If True and no CSV, generate sample data

    Returns:
        DataFrame with columns: date, D0, A14, CF
    """
    if csv_path and Path(csv_path).exists():
        print(f"Loading DOT metrics from {csv_path}")
        df = fetch_dot_metrics_from_csv(csv_path)
        # Filter date range
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        return df

    if use_sample:
        print("Generating sample DOT metrics (for demonstration)")
        print("To use real data, download from: https://www.transtats.bts.gov/DL_SelectFields.aspx")
        return generate_sample_dot_metrics(start_date, end_date)

    raise ValueError("No data source available. Provide csv_path or set use_sample=True")


def save_metrics(df: pd.DataFrame, output_path: str) -> None:
    """Save metrics to CSV file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved DOT metrics to {output_path}")


if __name__ == "__main__":
    # Example usage
    metrics = fetch_dot_metrics()
    print(f"\nDOT Metrics for American Airlines ({CARRIER_CODE})")
    print(f"Date range: {metrics['date'].min()} to {metrics['date'].max()}")
    print(f"Total days: {len(metrics)}")
    print(f"\nSummary Statistics:")
    print(metrics[['D0', 'A14', 'CF']].describe())

    # Save to file
    save_metrics(metrics, "data/aa_dot_metrics.csv")
