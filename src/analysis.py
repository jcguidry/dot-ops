"""
Correlation Analysis: Airline Operational Metrics vs Stock Trading Activity

This module performs statistical analysis to investigate correlations between
American Airlines operational performance (D0, A14, CF) and stock trading metrics.

Analysis includes:
1. Basic correlation analysis (Pearson, Spearman)
2. Lag analysis (do operational metrics predict stock movement?)
3. Granger causality testing
4. Rolling correlation analysis
5. Event study (extreme operational days)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import warnings
warnings.filterwarnings('ignore')

try:
    from scipy import stats
    from scipy.stats import pearsonr, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from statsmodels.tsa.stattools import grangercausalitytests
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

# Import local modules
from .dot_metrics import fetch_dot_metrics, save_metrics
from .stock_data import fetch_stock_data, save_stock_data


def align_datasets(
    dot_df: pd.DataFrame,
    stock_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Align DOT metrics with stock data by date.

    DOT data is daily (including weekends), stock data is trading days only.
    We forward-fill DOT metrics to trading days.

    Args:
        dot_df: DOT metrics DataFrame with 'date' column
        stock_df: Stock data DataFrame with 'date' column

    Returns:
        Merged DataFrame with aligned data
    """
    # Ensure date columns are datetime
    dot_df = dot_df.copy()
    stock_df = stock_df.copy()
    dot_df['date'] = pd.to_datetime(dot_df['date'])
    stock_df['date'] = pd.to_datetime(stock_df['date'])

    # Set date as index for both
    dot_df = dot_df.set_index('date')
    stock_df = stock_df.set_index('date')

    # Resample DOT data to trading days (forward fill weekends)
    # First, create a daily index covering the full range
    all_dates = pd.date_range(
        start=min(dot_df.index.min(), stock_df.index.min()),
        end=max(dot_df.index.max(), stock_df.index.max()),
        freq='D'
    )

    # Reindex DOT data to all dates and forward fill
    dot_daily = dot_df.reindex(all_dates, method='ffill')

    # Join with stock data (inner join keeps only trading days)
    merged = stock_df.join(dot_daily, how='inner', rsuffix='_dot')

    # Reset index
    merged = merged.reset_index().rename(columns={'index': 'date'})

    # Drop any rows with NaN in key columns
    key_cols = ['close', 'volume', 'D0', 'A14', 'CF']
    merged = merged.dropna(subset=[c for c in key_cols if c in merged.columns])

    return merged


def calculate_correlations(
    df: pd.DataFrame,
    operational_cols: List[str] = ['D0', 'A14', 'CF'],
    trading_cols: List[str] = ['daily_return', 'volume', 'volatility_5d', 'abnormal_volume']
) -> pd.DataFrame:
    """
    Calculate Pearson and Spearman correlations between operational and trading metrics.

    Args:
        df: Aligned DataFrame with all metrics
        operational_cols: Operational metric columns
        trading_cols: Trading metric columns

    Returns:
        DataFrame with correlation coefficients and p-values
    """
    results = []

    for op_col in operational_cols:
        if op_col not in df.columns:
            continue

        for tr_col in trading_cols:
            if tr_col not in df.columns:
                continue

            # Drop NaN for this pair
            valid = df[[op_col, tr_col]].dropna()

            if len(valid) < 30:  # Need minimum samples
                continue

            x, y = valid[op_col].values, valid[tr_col].values

            # Pearson correlation
            if SCIPY_AVAILABLE:
                pearson_r, pearson_p = pearsonr(x, y)
                spearman_r, spearman_p = spearmanr(x, y)
            else:
                pearson_r = np.corrcoef(x, y)[0, 1]
                pearson_p = np.nan
                spearman_r = np.nan
                spearman_p = np.nan

            results.append({
                'operational_metric': op_col,
                'trading_metric': tr_col,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'n_samples': len(valid),
                'significant_pearson': pearson_p < 0.05 if not np.isnan(pearson_p) else False,
                'significant_spearman': spearman_p < 0.05 if not np.isnan(spearman_p) else False
            })

    return pd.DataFrame(results)


def lag_correlation_analysis(
    df: pd.DataFrame,
    operational_cols: List[str] = ['D0', 'A14', 'CF'],
    trading_col: str = 'daily_return',
    max_lag: int = 5
) -> pd.DataFrame:
    """
    Analyze lagged correlations to see if operational metrics predict stock movement.

    Args:
        df: Aligned DataFrame
        operational_cols: Operational metric columns
        trading_col: Target trading metric
        max_lag: Maximum lag in trading days to test

    Returns:
        DataFrame with lag correlation results
    """
    results = []

    for op_col in operational_cols:
        if op_col not in df.columns:
            continue

        for lag in range(-max_lag, max_lag + 1):
            # Positive lag: operational metric leads (predicts) stock
            # Negative lag: stock leads operational metric
            if lag >= 0:
                op_data = df[op_col].iloc[:-lag] if lag > 0 else df[op_col]
                tr_data = df[trading_col].iloc[lag:] if lag > 0 else df[trading_col]
            else:
                op_data = df[op_col].iloc[-lag:]
                tr_data = df[trading_col].iloc[:lag]

            # Align lengths
            min_len = min(len(op_data), len(tr_data))
            op_data = op_data.iloc[:min_len].values
            tr_data = tr_data.iloc[:min_len].values

            # Remove NaN
            valid_mask = ~(np.isnan(op_data) | np.isnan(tr_data))
            op_data = op_data[valid_mask]
            tr_data = tr_data[valid_mask]

            if len(op_data) < 30:
                continue

            if SCIPY_AVAILABLE:
                r, p = pearsonr(op_data, tr_data)
            else:
                r = np.corrcoef(op_data, tr_data)[0, 1]
                p = np.nan

            results.append({
                'operational_metric': op_col,
                'trading_metric': trading_col,
                'lag_days': lag,
                'correlation': r,
                'p_value': p,
                'n_samples': len(op_data),
                'interpretation': _interpret_lag(lag)
            })

    return pd.DataFrame(results)


def _interpret_lag(lag: int) -> str:
    """Interpret the meaning of a lag value."""
    if lag > 0:
        return f"Operational metric leads stock by {lag} day(s)"
    elif lag < 0:
        return f"Stock leads operational metric by {-lag} day(s)"
    else:
        return "Same-day correlation"


def granger_causality_analysis(
    df: pd.DataFrame,
    operational_cols: List[str] = ['D0', 'A14', 'CF'],
    trading_col: str = 'daily_return',
    max_lag: int = 5
) -> pd.DataFrame:
    """
    Perform Granger causality tests to determine if operational metrics
    can predict stock returns.

    Args:
        df: Aligned DataFrame
        operational_cols: Operational metric columns
        trading_col: Target trading metric
        max_lag: Maximum lag for Granger test

    Returns:
        DataFrame with Granger causality results
    """
    if not STATSMODELS_AVAILABLE:
        print("statsmodels not available, skipping Granger causality analysis")
        return pd.DataFrame()

    results = []

    for op_col in operational_cols:
        if op_col not in df.columns:
            continue

        # Prepare data (need to handle NaN)
        test_data = df[[trading_col, op_col]].dropna()

        if len(test_data) < max_lag * 2 + 10:
            continue

        try:
            # Test if operational metric Granger-causes trading metric
            gc_result = grangercausalitytests(
                test_data[[trading_col, op_col]],
                maxlag=max_lag,
                verbose=False
            )

            for lag in range(1, max_lag + 1):
                f_stat = gc_result[lag][0]['ssr_ftest'][0]
                p_value = gc_result[lag][0]['ssr_ftest'][1]

                results.append({
                    'operational_metric': op_col,
                    'trading_metric': trading_col,
                    'lag': lag,
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'granger_causes': p_value < 0.05,
                    'direction': f"{op_col} -> {trading_col}"
                })

        except Exception as e:
            print(f"Granger test failed for {op_col}: {e}")

    return pd.DataFrame(results)


def rolling_correlation_analysis(
    df: pd.DataFrame,
    operational_col: str = 'D0',
    trading_col: str = 'daily_return',
    window: int = 30
) -> pd.DataFrame:
    """
    Calculate rolling correlations to see how relationships change over time.

    Args:
        df: Aligned DataFrame
        operational_col: Operational metric column
        trading_col: Trading metric column
        window: Rolling window size in trading days

    Returns:
        DataFrame with rolling correlation values
    """
    if operational_col not in df.columns or trading_col not in df.columns:
        return pd.DataFrame()

    rolling_corr = df[operational_col].rolling(window=window).corr(df[trading_col])

    result = df[['date']].copy()
    result['rolling_correlation'] = rolling_corr
    result['operational_metric'] = operational_col
    result['trading_metric'] = trading_col
    result['window'] = window

    return result.dropna()


def event_study_analysis(
    df: pd.DataFrame,
    operational_col: str = 'CF',
    threshold_percentile: float = 90,
    window_before: int = 2,
    window_after: int = 5
) -> Dict:
    """
    Analyze stock behavior around extreme operational events.

    Args:
        df: Aligned DataFrame
        operational_col: Operational metric to analyze (e.g., 'CF' for cancellations)
        threshold_percentile: Percentile threshold for "extreme" events
        window_before: Trading days before event
        window_after: Trading days after event

    Returns:
        Dictionary with event study results
    """
    if operational_col not in df.columns:
        return {}

    # Find extreme events
    threshold = df[operational_col].quantile(threshold_percentile / 100)
    extreme_mask = df[operational_col] >= threshold
    extreme_dates = df.loc[extreme_mask, 'date'].tolist()

    # Analyze returns around extreme events
    cumulative_returns = []
    abnormal_volumes = []

    for event_date in extreme_dates:
        event_idx = df[df['date'] == event_date].index[0]

        # Get window
        start_idx = max(0, event_idx - window_before)
        end_idx = min(len(df), event_idx + window_after + 1)

        window_data = df.iloc[start_idx:end_idx]

        if len(window_data) >= window_before + window_after:
            # Cumulative return over window
            cum_return = (1 + window_data['daily_return'].fillna(0) / 100).prod() - 1
            cumulative_returns.append(cum_return * 100)

            # Average abnormal volume
            if 'abnormal_volume' in window_data.columns:
                avg_abn_vol = window_data['abnormal_volume'].mean()
                abnormal_volumes.append(avg_abn_vol)

    return {
        'metric': operational_col,
        'threshold_value': threshold,
        'n_events': len(extreme_dates),
        'avg_cumulative_return': np.mean(cumulative_returns) if cumulative_returns else np.nan,
        'std_cumulative_return': np.std(cumulative_returns) if cumulative_returns else np.nan,
        'avg_abnormal_volume': np.mean(abnormal_volumes) if abnormal_volumes else np.nan,
        'event_dates': extreme_dates[:10]  # First 10 for reference
    }


def generate_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Generate full correlation matrix for all numeric columns."""
    numeric_cols = ['D0', 'A14', 'CF', 'close', 'volume', 'daily_return',
                    'volatility_5d', 'abnormal_volume']
    available_cols = [c for c in numeric_cols if c in df.columns]

    return df[available_cols].corr()


def run_full_analysis(
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31",
    use_sample: bool = True,
    output_dir: str = "output"
) -> Dict:
    """
    Run complete correlation analysis pipeline.

    Args:
        start_date: Start date for analysis
        end_date: End date for analysis
        use_sample: Use sample data (True) or fetch real data (False)
        output_dir: Directory for output files

    Returns:
        Dictionary with all analysis results
    """
    print("=" * 60)
    print("AIRLINE METRICS & STOCK CORRELATION ANALYSIS")
    print("American Airlines (AAL)")
    print("=" * 60)

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(parents=True, exist_ok=True)

    # Fetch data
    print("\n1. FETCHING DATA")
    print("-" * 40)

    dot_df = fetch_dot_metrics(start_date, end_date, use_sample=use_sample)
    save_metrics(dot_df, "data/aa_dot_metrics.csv")
    print(f"   DOT metrics: {len(dot_df)} days")

    stock_df = fetch_stock_data(start_date=start_date, end_date=end_date, use_sample=use_sample)
    save_stock_data(stock_df, "data/aal_stock.csv")
    print(f"   Stock data: {len(stock_df)} trading days")

    # Align datasets
    print("\n2. ALIGNING DATASETS")
    print("-" * 40)

    aligned = align_datasets(dot_df, stock_df)
    aligned.to_csv(f"{output_dir}/aligned_data.csv", index=False)
    print(f"   Aligned data: {len(aligned)} trading days")
    print(f"   Date range: {aligned['date'].min()} to {aligned['date'].max()}")

    # Basic correlations
    print("\n3. CORRELATION ANALYSIS")
    print("-" * 40)

    correlations = calculate_correlations(aligned)
    correlations.to_csv(f"{output_dir}/correlations.csv", index=False)
    print("\n   Pearson Correlations (significant at p<0.05 marked with *):")

    for _, row in correlations.iterrows():
        sig = "*" if row['significant_pearson'] else " "
        print(f"   {row['operational_metric']:4} vs {row['trading_metric']:15}: "
              f"r={row['pearson_r']:+.3f} {sig} (p={row['pearson_p']:.4f})")

    # Lag analysis
    print("\n4. LAG CORRELATION ANALYSIS")
    print("-" * 40)

    lag_results = lag_correlation_analysis(aligned)
    lag_results.to_csv(f"{output_dir}/lag_correlations.csv", index=False)

    # Find strongest lag correlations
    if not lag_results.empty:
        for op_col in ['D0', 'A14', 'CF']:
            op_lags = lag_results[lag_results['operational_metric'] == op_col]
            if not op_lags.empty:
                best_lag = op_lags.loc[op_lags['correlation'].abs().idxmax()]
                print(f"   {op_col}: Strongest correlation at lag={int(best_lag['lag_days'])} "
                      f"(r={best_lag['correlation']:+.3f})")

    # Granger causality
    print("\n5. GRANGER CAUSALITY TESTS")
    print("-" * 40)

    granger_results = granger_causality_analysis(aligned)
    if not granger_results.empty:
        granger_results.to_csv(f"{output_dir}/granger_causality.csv", index=False)
        significant = granger_results[granger_results['granger_causes']]
        if len(significant) > 0:
            print("   Significant Granger causality found:")
            for _, row in significant.iterrows():
                print(f"   {row['direction']} at lag {row['lag']} (p={row['p_value']:.4f})")
        else:
            print("   No significant Granger causality detected")
    else:
        print("   Skipped (statsmodels not available)")

    # Event study
    print("\n6. EVENT STUDY: HIGH CANCELLATION DAYS")
    print("-" * 40)

    event_results = event_study_analysis(aligned, 'CF', threshold_percentile=90)
    if event_results:
        print(f"   Cancellation threshold (90th percentile): {event_results['threshold_value']:.2f}%")
        print(f"   Number of extreme events: {event_results['n_events']}")
        print(f"   Avg cumulative return around events: {event_results['avg_cumulative_return']:.2f}%")
        print(f"   Avg abnormal volume: {event_results['avg_abnormal_volume']:.2f}x normal")

    # Correlation matrix
    print("\n7. CORRELATION MATRIX")
    print("-" * 40)

    corr_matrix = generate_correlation_matrix(aligned)
    corr_matrix.to_csv(f"{output_dir}/correlation_matrix.csv")
    print("\n" + corr_matrix.round(3).to_string())

    # Summary
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\nOutput files saved to: {output_dir}/")
    print("  - aligned_data.csv")
    print("  - correlations.csv")
    print("  - lag_correlations.csv")
    print("  - granger_causality.csv")
    print("  - correlation_matrix.csv")

    return {
        'aligned_data': aligned,
        'correlations': correlations,
        'lag_correlations': lag_results,
        'granger_causality': granger_results,
        'event_study': event_results,
        'correlation_matrix': corr_matrix
    }


if __name__ == "__main__":
    results = run_full_analysis(use_sample=True)
