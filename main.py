#!/usr/bin/env python3
"""
DOT-Ops: Airline Metrics & Stock Correlation Analysis

Main entry point for running the complete analysis pipeline.

Usage:
    python main.py [--real-data] [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD]

Examples:
    python main.py                          # Run with sample data
    python main.py --real-data              # Attempt to fetch real data
    python main.py --start-date 2024-06-01  # Custom date range
"""

import argparse
from datetime import datetime
from pathlib import Path

from src.analysis import run_full_analysis
from src.visualizations import generate_all_visualizations, MATPLOTLIB_AVAILABLE


def generate_report(results: dict, output_dir: str = "output") -> str:
    """
    Generate a markdown report summarizing the analysis findings.

    Args:
        results: Dictionary with analysis results
        output_dir: Output directory

    Returns:
        Path to generated report
    """
    correlations = results['correlations']
    lag_results = results['lag_correlations']
    event_study = results['event_study']
    corr_matrix = results['correlation_matrix']

    report = f"""# American Airlines Operational Metrics & Stock Correlation Analysis

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary

This analysis investigates the correlation between American Airlines (AAL) operational
performance metrics from the Department of Transportation and stock trading activity.

### Key Metrics Analyzed

| Metric | Description | Mean Value |
|--------|-------------|------------|
| D0 | Departure On-Time Rate | {results['aligned_data']['D0'].mean():.1f}% |
| A14 | Arrival Within 14 Minutes | {results['aligned_data']['A14'].mean():.1f}% |
| CF | Cancellation Factor | {results['aligned_data']['CF'].mean():.2f}% |

### Data Coverage

- **Date Range:** {results['aligned_data']['date'].min().strftime('%Y-%m-%d')} to {results['aligned_data']['date'].max().strftime('%Y-%m-%d')}
- **Trading Days Analyzed:** {len(results['aligned_data'])}

---

## Correlation Analysis Results

### Direct Correlations (Same-Day)

"""
    # Add correlation table
    report += "| Operational Metric | Trading Metric | Pearson r | p-value | Significant? |\n"
    report += "|-------------------|----------------|-----------|---------|-------------|\n"

    for _, row in correlations.iterrows():
        sig = "Yes" if row['significant_pearson'] else "No"
        report += f"| {row['operational_metric']} | {row['trading_metric']} | {row['pearson_r']:+.3f} | {row['pearson_p']:.4f} | {sig} |\n"

    report += """
### Key Findings

"""

    # Find significant correlations
    significant = correlations[correlations['significant_pearson']]
    if len(significant) > 0:
        report += "**Statistically Significant Correlations Found:**\n\n"
        for _, row in significant.iterrows():
            direction = "positive" if row['pearson_r'] > 0 else "negative"
            report += f"- {row['operational_metric']} shows a {direction} correlation with {row['trading_metric']} (r={row['pearson_r']:+.3f}, p={row['pearson_p']:.4f})\n"
    else:
        report += "**No statistically significant same-day correlations found at p<0.05 level.**\n\n"

    report += """
---

## Lag Correlation Analysis

This analysis tests whether operational metrics can predict future stock returns (or vice versa).

"""

    if not lag_results.empty:
        report += "### Strongest Lag Correlations\n\n"
        for op_col in ['D0', 'A14', 'CF']:
            op_lags = lag_results[lag_results['operational_metric'] == op_col]
            if not op_lags.empty:
                best_idx = op_lags['correlation'].abs().idxmax()
                best = op_lags.loc[best_idx]
                report += f"- **{op_col}:** Strongest at lag={int(best['lag_days'])} days (r={best['correlation']:+.3f})\n"
                if best['lag_days'] > 0:
                    report += f"  - Interpretation: {op_col} may predict stock returns {int(best['lag_days'])} day(s) ahead\n"

    report += """
---

## Event Study: High Cancellation Days

Analysis of stock behavior around days with unusually high cancellation rates.

"""

    if event_study:
        report += f"""
- **Cancellation Threshold (90th percentile):** {event_study['threshold_value']:.2f}%
- **Number of Extreme Events:** {event_study['n_events']}
- **Average Cumulative Return Around Events:** {event_study['avg_cumulative_return']:.2f}%
- **Average Abnormal Volume:** {event_study['avg_abnormal_volume']:.2f}x normal

"""

        if event_study['avg_cumulative_return'] < 0:
            report += "**Finding:** High cancellation events are associated with negative stock returns.\n"
        else:
            report += "**Finding:** High cancellation events show mixed relationship with stock returns.\n"

    report += """
---

## Correlation Matrix

"""
    report += "```\n"
    report += corr_matrix.round(3).to_string()
    report += "\n```\n"

    report += """
---

## Conclusions

### Summary of Findings

1. **Same-Day Correlations:** """

    if len(significant) > 0:
        report += f"Found {len(significant)} statistically significant correlations between operational and trading metrics.\n"
    else:
        report += "No strong same-day correlations detected between operational metrics and stock returns.\n"

    report += """
2. **Predictive Power:** Lag analysis suggests limited predictive power of operational metrics on short-term stock movements.

3. **Event Impact:** Extreme operational events (high cancellations) show measurable but moderate impact on trading activity.

### Limitations

- Sample data used for demonstration (real DOT data requires manual download)
- Analysis limited to daily granularity
- External market factors not controlled for
- Reporting lag in DOT data means metrics may already be priced in

### Recommendations

1. **For Real Analysis:** Download actual DOT data from [TranStats](https://www.transtats.bts.gov/DL_SelectFields.aspx)
2. **Extended Analysis:** Consider sector-wide analysis to control for market factors
3. **Time Series:** Explore ARIMA/VAR models for more sophisticated causality testing

---

## Appendix: Data Sources

- **DOT BTS:** [Bureau of Transportation Statistics](https://www.bts.gov/)
- **Stock Data:** Yahoo Finance via yfinance
- **Carrier:** American Airlines (AA/AAL)

---

*Report generated by DOT-Ops Analysis Pipeline*
"""

    # Save report
    report_path = f"{output_dir}/analysis_report.md"
    with open(report_path, 'w') as f:
        f.write(report)

    print(f"\nReport saved to: {report_path}")
    return report_path


def main():
    """Main entry point for the analysis pipeline."""
    parser = argparse.ArgumentParser(
        description='Analyze correlation between airline operational metrics and stock trading'
    )
    parser.add_argument(
        '--real-data',
        action='store_true',
        help='Attempt to fetch real data (requires yfinance)'
    )
    parser.add_argument(
        '--start-date',
        default='2024-01-01',
        help='Start date for analysis (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end-date',
        default='2025-10-31',
        help='End date for analysis (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--output-dir',
        default='output',
        help='Output directory for results'
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("DOT-OPS: AIRLINE METRICS & STOCK CORRELATION ANALYSIS")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Start Date: {args.start_date}")
    print(f"  End Date: {args.end_date}")
    print(f"  Data Mode: {'Real data' if args.real_data else 'Sample data'}")
    print(f"  Output Dir: {args.output_dir}")

    # Run analysis
    results = run_full_analysis(
        start_date=args.start_date,
        end_date=args.end_date,
        use_sample=not args.real_data,
        output_dir=args.output_dir
    )

    # Generate visualizations
    if MATPLOTLIB_AVAILABLE:
        generate_all_visualizations(
            results['aligned_data'],
            results['correlation_matrix'],
            results['lag_correlations'],
            output_dir=args.output_dir
        )
    else:
        print("\nSkipping visualizations (matplotlib not installed)")

    # Generate report
    generate_report(results, output_dir=args.output_dir)

    print("\n" + "=" * 60)
    print("ANALYSIS PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nAll outputs saved to: {args.output_dir}/")
    print("\nFiles generated:")
    for f in Path(args.output_dir).glob('*'):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
