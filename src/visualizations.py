"""
Visualization Module for Airline Metrics & Stock Correlation Analysis

Generates charts and visualizations for the analysis results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Visualizations disabled.")

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False


def setup_style():
    """Configure matplotlib style for consistent visualizations."""
    if not MATPLOTLIB_AVAILABLE:
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10


def plot_time_series_dual_axis(
    df: pd.DataFrame,
    date_col: str = 'date',
    metric1_col: str = 'D0',
    metric2_col: str = 'close',
    title: str = 'Operational Metrics vs Stock Price',
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot two metrics on dual y-axes over time.

    Args:
        df: DataFrame with data
        date_col: Date column name
        metric1_col: First metric (left y-axis)
        metric2_col: Second metric (right y-axis)
        title: Chart title
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping visualization")
        return None

    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Plot first metric
    color1 = '#1f77b4'
    ax1.set_xlabel('Date')
    ax1.set_ylabel(metric1_col, color=color1)
    ax1.plot(df[date_col], df[metric1_col], color=color1, alpha=0.8, linewidth=1)
    ax1.tick_params(axis='y', labelcolor=color1)

    # Create second y-axis
    ax2 = ax1.twinx()
    color2 = '#ff7f0e'
    ax2.set_ylabel(metric2_col, color=color2)
    ax2.plot(df[date_col], df[metric2_col], color=color2, alpha=0.8, linewidth=1)
    ax2.tick_params(axis='y', labelcolor=color2)

    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)

    plt.title(title)
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = 'Correlation Matrix: Operational & Trading Metrics',
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot correlation matrix as heatmap.

    Args:
        corr_matrix: Correlation matrix DataFrame
        title: Chart title
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE:
        return None

    fig, ax = plt.subplots(figsize=(10, 8))

    if SEABORN_AVAILABLE:
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            square=True,
            linewidths=0.5
        )
    else:
        # Fallback without seaborn
        im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_matrix.columns)))
        ax.set_yticks(range(len(corr_matrix.index)))
        ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr_matrix.index)
        plt.colorbar(im, ax=ax)

        # Add text annotations
        for i in range(len(corr_matrix.index)):
            for j in range(len(corr_matrix.columns)):
                val = corr_matrix.iloc[i, j]
                color = 'white' if abs(val) > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color)

    ax.set_title(title)
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def plot_lag_correlations(
    lag_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot lag correlation analysis results.

    Args:
        lag_df: Lag correlation results DataFrame
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE or lag_df.empty:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metrics = ['D0', 'A14', 'CF']
    colors = ['#1f77b4', '#2ca02c', '#d62728']

    for ax, metric, color in zip(axes, metrics, colors):
        metric_data = lag_df[lag_df['operational_metric'] == metric]
        if not metric_data.empty:
            ax.bar(metric_data['lag_days'], metric_data['correlation'], color=color, alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
            ax.set_xlabel('Lag (days)')
            ax.set_ylabel('Correlation')
            ax.set_title(f'{metric} vs Daily Return\n(+lag: metric leads stock)')

            # Add significance bands (approximate)
            n = metric_data['n_samples'].iloc[0] if 'n_samples' in metric_data.columns else 100
            sig_level = 1.96 / np.sqrt(n)
            ax.axhline(y=sig_level, color='red', linestyle=':', alpha=0.5)
            ax.axhline(y=-sig_level, color='red', linestyle=':', alpha=0.5)

    fig.suptitle('Lag Correlation Analysis: Operational Metrics vs Stock Returns', y=1.02)
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def plot_scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = None,
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot scatter plot with regression line.

    Args:
        df: DataFrame with data
        x_col: X-axis column
        y_col: Y-axis column
        title: Chart title
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE:
        return None

    fig, ax = plt.subplots(figsize=(10, 6))

    # Remove NaN
    valid = df[[x_col, y_col]].dropna()
    x, y = valid[x_col].values, valid[y_col].values

    # Scatter plot
    ax.scatter(x, y, alpha=0.5, s=20)

    # Add regression line
    if len(x) > 2:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), "r-", linewidth=2, label=f'y = {z[0]:.4f}x + {z[1]:.4f}')

        # Calculate R-squared
        r_squared = 1 - (np.sum((y - p(x))**2) / np.sum((y - np.mean(y))**2))
        ax.text(0.05, 0.95, f'R² = {r_squared:.4f}', transform=ax.transAxes,
                fontsize=10, verticalalignment='top')

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f'{x_col} vs {y_col}')
    ax.legend()
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def plot_rolling_correlation(
    df: pd.DataFrame,
    operational_col: str = 'D0',
    trading_col: str = 'daily_return',
    window: int = 30,
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot rolling correlation over time.

    Args:
        df: Aligned DataFrame
        operational_col: Operational metric column
        trading_col: Trading metric column
        window: Rolling window size
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE:
        return None

    fig, ax = plt.subplots(figsize=(14, 5))

    # Calculate rolling correlation
    rolling_corr = df[operational_col].rolling(window=window).corr(df[trading_col])

    ax.plot(df['date'], rolling_corr, color='#1f77b4', linewidth=1)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.fill_between(df['date'], rolling_corr, 0, alpha=0.3)

    # Add significance bands
    n = window
    sig_level = 1.96 / np.sqrt(n)
    ax.axhline(y=sig_level, color='red', linestyle=':', alpha=0.5, label='95% significance')
    ax.axhline(y=-sig_level, color='red', linestyle=':', alpha=0.5)

    ax.set_xlabel('Date')
    ax.set_ylabel('Correlation')
    ax.set_title(f'Rolling {window}-Day Correlation: {operational_col} vs {trading_col}')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    ax.legend()
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def plot_operational_metrics_overview(
    df: pd.DataFrame,
    output_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """
    Plot overview of all operational metrics over time.

    Args:
        df: DataFrame with operational metrics
        output_path: Path to save figure

    Returns:
        Matplotlib figure object
    """
    if not MATPLOTLIB_AVAILABLE:
        return None

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # D0 - Departure On-Time
    axes[0].plot(df['date'], df['D0'], color='#1f77b4', linewidth=1)
    axes[0].fill_between(df['date'], df['D0'], alpha=0.3)
    axes[0].set_ylabel('D0 (%)')
    axes[0].set_title('Departure On-Time Rate (D0)')
    axes[0].axhline(y=df['D0'].mean(), color='red', linestyle='--', alpha=0.5, label=f'Mean: {df["D0"].mean():.1f}%')
    axes[0].legend()

    # A14 - Arrival within 14 min
    axes[1].plot(df['date'], df['A14'], color='#2ca02c', linewidth=1)
    axes[1].fill_between(df['date'], df['A14'], alpha=0.3, color='#2ca02c')
    axes[1].set_ylabel('A14 (%)')
    axes[1].set_title('Arrival Within 14 Minutes (A14)')
    axes[1].axhline(y=df['A14'].mean(), color='red', linestyle='--', alpha=0.5, label=f'Mean: {df["A14"].mean():.1f}%')
    axes[1].legend()

    # CF - Cancellation Factor
    axes[2].plot(df['date'], df['CF'], color='#d62728', linewidth=1)
    axes[2].fill_between(df['date'], df['CF'], alpha=0.3, color='#d62728')
    axes[2].set_ylabel('CF (%)')
    axes[2].set_title('Cancellation Factor (CF)')
    axes[2].axhline(y=df['CF'].mean(), color='blue', linestyle='--', alpha=0.5, label=f'Mean: {df["CF"].mean():.1f}%')
    axes[2].legend()

    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)

    fig.suptitle('American Airlines Operational Performance Metrics', y=1.02, fontsize=14)
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    return fig


def generate_all_visualizations(
    aligned_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    lag_df: pd.DataFrame,
    output_dir: str = "output"
) -> Dict[str, plt.Figure]:
    """
    Generate all visualizations for the analysis.

    Args:
        aligned_df: Aligned data DataFrame
        corr_matrix: Correlation matrix
        lag_df: Lag correlation results
        output_dir: Output directory

    Returns:
        Dictionary of figure objects
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping all visualizations")
        return {}

    setup_style()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    figures = {}

    print("\nGenerating visualizations...")

    # 1. Operational metrics overview
    fig = plot_operational_metrics_overview(
        aligned_df,
        output_path=f"{output_dir}/01_operational_metrics.png"
    )
    if fig:
        figures['operational_metrics'] = fig

    # 2. Time series dual axis
    fig = plot_time_series_dual_axis(
        aligned_df,
        metric1_col='D0',
        metric2_col='close',
        title='On-Time Departure Rate vs AAL Stock Price',
        output_path=f"{output_dir}/02_d0_vs_price.png"
    )
    if fig:
        figures['d0_vs_price'] = fig

    # 3. Correlation heatmap
    fig = plot_correlation_heatmap(
        corr_matrix,
        output_path=f"{output_dir}/03_correlation_heatmap.png"
    )
    if fig:
        figures['correlation_heatmap'] = fig

    # 4. Lag correlations
    fig = plot_lag_correlations(
        lag_df,
        output_path=f"{output_dir}/04_lag_correlations.png"
    )
    if fig:
        figures['lag_correlations'] = fig

    # 5. Scatter plots
    for op_col in ['D0', 'A14', 'CF']:
        fig = plot_scatter_with_regression(
            aligned_df,
            op_col,
            'daily_return',
            title=f'{op_col} vs Daily Stock Return',
            output_path=f"{output_dir}/05_scatter_{op_col.lower()}_return.png"
        )
        if fig:
            figures[f'scatter_{op_col}'] = fig

    # 6. Rolling correlation
    fig = plot_rolling_correlation(
        aligned_df,
        'D0',
        'daily_return',
        window=30,
        output_path=f"{output_dir}/06_rolling_correlation.png"
    )
    if fig:
        figures['rolling_correlation'] = fig

    # Close all figures to free memory
    plt.close('all')

    print(f"Generated {len(figures)} visualizations in {output_dir}/")

    return figures


if __name__ == "__main__":
    # Test with sample data
    from .analysis import run_full_analysis

    results = run_full_analysis(use_sample=True)

    generate_all_visualizations(
        results['aligned_data'],
        results['correlation_matrix'],
        results['lag_correlations'],
        output_dir="output"
    )
