# Product Requirements Document: Airline Metrics & Stock Correlation Analysis

## Executive Summary

This project analyzes the correlation between American Airlines (AAL) operational performance metrics from the Department of Transportation (DOT) and stock trading activity. The goal is to determine whether operational performance indicators predict or correlate with market behavior.

---

## 1. Problem Statement

**Business Question:** Is there a measurable correlation between American Airlines' operational performance (on-time departures, arrivals, cancellations) and stock trading activity (price, volume, volatility)?

**Hypothesis:** Poor operational performance metrics may lead to:
- Negative price movements
- Increased trading volume (investor reaction)
- Higher volatility

---

## 2. Key Metrics

### Operational Performance Metrics (DOT)
| Metric | Description | Source |
|--------|-------------|--------|
| **D0** | Departure On-Time (% of flights departing within 0 minutes of scheduled time) | DOT BTS |
| **A14** | Arrival within 14 minutes (% of flights arriving within 14 min of scheduled time) | DOT BTS |
| **CF** | Cancellation Factor (% of flights cancelled) | DOT BTS |

### Stock Trading Metrics
| Metric | Description | Source |
|--------|-------------|--------|
| **Close Price** | Daily closing stock price | Yahoo Finance/Alpha Vantage |
| **Volume** | Daily trading volume | Yahoo Finance/Alpha Vantage |
| **Daily Return** | Percentage change from previous close | Calculated |
| **Volatility** | Rolling standard deviation of returns | Calculated |

---

## 3. Data Sources

### 3.1 DOT Bureau of Transportation Statistics (BTS)
- **API:** BTS On-Time Performance Data
- **URL:** https://www.transtats.bts.gov/
- **Carrier Code:** AA (American Airlines)
- **Data Granularity:** Daily flight-level data aggregated by day
- **Time Range:** Most recent 12-24 months

### 3.2 Stock Market Data
- **Primary:** Yahoo Finance API (yfinance)
- **Ticker:** AAL
- **Data Points:** OHLCV (Open, High, Low, Close, Volume)
- **Time Range:** Matching DOT data period

---

## 4. Technical Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION                           │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐              ┌─────────────────┐          │
│  │   DOT BTS API   │              │  Yahoo Finance  │          │
│  │  (Airline Data) │              │  (Stock Data)   │          │
│  └────────┬────────┘              └────────┬────────┘          │
│           │                                 │                   │
│           ▼                                 ▼                   │
│  ┌─────────────────┐              ┌─────────────────┐          │
│  │ metrics_fetcher │              │  stock_fetcher  │          │
│  └────────┬────────┘              └────────┬────────┘          │
│           │                                 │                   │
│           └─────────────┬───────────────────┘                   │
│                         ▼                                       │
├─────────────────────────────────────────────────────────────────┤
│                      DATA STORAGE                               │
├─────────────────────────────────────────────────────────────────┤
│                 ┌─────────────────┐                             │
│                 │   CSV / Parquet │                             │
│                 │   Data Files    │                             │
│                 └────────┬────────┘                             │
│                          │                                      │
├─────────────────────────────────────────────────────────────────┤
│                       ANALYSIS                                  │
├─────────────────────────────────────────────────────────────────┤
│                          ▼                                      │
│                 ┌─────────────────┐                             │
│                 │   Correlation   │                             │
│                 │    Analysis     │                             │
│                 └────────┬────────┘                             │
│                          │                                      │
│    ┌─────────────────────┼─────────────────────┐               │
│    ▼                     ▼                     ▼               │
│ ┌──────┐           ┌──────────┐         ┌──────────┐          │
│ │Pearson│          │ Granger  │         │  Lag     │          │
│ │Correl.│          │ Causality│         │ Analysis │          │
│ └──────┘           └──────────┘         └──────────┘          │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    VISUALIZATION                                │
├─────────────────────────────────────────────────────────────────┤
│  ┌────────────┐  ┌────────────┐  ┌────────────┐               │
│  │ Time Series│  │ Correlation│  │  Scatter   │               │
│  │   Charts   │  │  Heatmaps  │  │   Plots    │               │
│  └────────────┘  └────────────┘  └────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Implementation Strategy

### Phase 1: Data Infrastructure
1. Set up Python project with package management
2. Implement DOT data fetcher
3. Implement stock data fetcher
4. Create data storage layer

### Phase 2: Data Processing
1. Clean and normalize operational metrics
2. Align time series (handle weekends/holidays)
3. Calculate derived metrics (returns, volatility, rolling averages)

### Phase 3: Analysis
1. Compute correlation matrices
2. Perform lag analysis (does operational data predict stock movement?)
3. Granger causality testing
4. Statistical significance testing

### Phase 4: Visualization & Reporting
1. Time series visualizations
2. Correlation heatmaps
3. Scatter plots with regression lines
4. Executive summary report

---

## 6. Success Criteria

| Criterion | Target |
|-----------|--------|
| Data Coverage | Minimum 12 months of aligned data |
| Correlation Analysis | Complete matrix for all metric pairs |
| Statistical Significance | p-values < 0.05 for key findings |
| Lag Analysis | Test lags from 0 to 5 trading days |
| Deliverables | Visualizations + summary report |

---

## 7. Assumptions & Constraints

### Assumptions
- DOT data is publicly available and accessible
- Stock data can be retrieved via free APIs
- Daily granularity is sufficient for analysis
- Weekend/holiday alignment is handled by forward-filling

### Constraints
- DOT data may have reporting delays (30-60 days)
- Some trading days may not have operational data
- Market factors beyond operational performance affect stock price

---

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| DOT API unavailability | High | Use cached/sample data as fallback |
| Data alignment issues | Medium | Implement robust date matching logic |
| Spurious correlations | Medium | Use multiple statistical tests |
| Insufficient data | High | Extend time range or use synthetic data for testing |

---

## 9. Deliverables

1. **Data Pipeline** - Automated fetchers for DOT and stock data
2. **Analysis Module** - Correlation and statistical analysis code
3. **Visualizations** - Charts showing relationships between metrics
4. **Report** - Summary of findings with actionable insights

---

## 10. Timeline

| Phase | Deliverable |
|-------|-------------|
| Phase 1 | Project setup + data fetchers |
| Phase 2 | Data processing pipeline |
| Phase 3 | Correlation analysis |
| Phase 4 | Visualizations + report |

---

*Document Version: 1.0*
*Created: January 2026*
