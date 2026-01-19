# DOT-Ops: Airline Metrics & Stock Correlation Analysis

Analyzing correlation between American Airlines (AAL) operational performance metrics and stock trading activity.

## Overview

This project investigates whether operational performance indicators from the Department of Transportation (DOT) correlate with or predict stock market behavior for American Airlines.

## Key Metrics Analyzed

### Operational Metrics (DOT)
- **D0**: Departure On-Time (% departing exactly on schedule)
- **A14**: Arrival within 14 minutes of scheduled time
- **CF**: Cancellation Factor (% of flights cancelled)

### Stock Metrics
- Daily closing price
- Trading volume
- Daily returns
- Volatility

## Project Structure

```
dot-ops/
├── docs/
│   └── PRD.md              # Product Requirements Document
├── src/
│   ├── __init__.py
│   ├── dot_metrics.py      # DOT data fetcher
│   ├── stock_data.py       # Stock data fetcher
│   └── analysis.py         # Correlation analysis
├── data/
│   └── (generated data files)
├── output/
│   └── (analysis results & visualizations)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python -m src.analysis
```

## Data Sources

- **DOT BTS**: Bureau of Transportation Statistics On-Time Performance
- **Yahoo Finance**: Stock price and volume data via yfinance

## License

MIT
