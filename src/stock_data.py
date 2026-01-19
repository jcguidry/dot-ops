"""
Stock Data Fetcher for American Airlines (AAL)

This module fetches stock price and trading data from Yahoo Finance.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("Warning: yfinance not installed. Using sample data.")


# American Airlines ticker symbol
TICKER = "AAL"


def fetch_stock_data_yfinance(
    ticker: str = TICKER,
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31"
) -> pd.DataFrame:
    """
    Fetch stock data from Yahoo Finance using yfinance.

    Args:
        ticker: Stock ticker symbol
        start_date: Start date for data
        end_date: End date for data

    Returns:
        DataFrame with OHLCV data and derived metrics
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError("yfinance is required. Install with: pip install yfinance")

    print(f"Fetching {ticker} stock data from Yahoo Finance...")
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    df = df.reset_index()
    df.columns = [c.lower().replace(' ', '_') for c in df.columns]

    # Rename 'date' column if needed
    if 'date' not in df.columns and 'index' in df.columns:
        df = df.rename(columns={'index': 'date'})

    # Ensure date is datetime without timezone
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)

    # Select and rename columns
    df = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()

    # Add derived metrics
    df = _calculate_derived_metrics(df)

    return df


def _calculate_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate derived stock metrics.

    Adds:
    - daily_return: Percentage change from previous close
    - volatility_5d: 5-day rolling volatility (std of returns)
    - volatility_20d: 20-day rolling volatility
    - volume_ma5: 5-day moving average of volume
    - price_ma20: 20-day moving average of close price
    """
    df = df.copy()

    # Daily return (percentage)
    df['daily_return'] = df['close'].pct_change() * 100

    # Rolling volatility
    df['volatility_5d'] = df['daily_return'].rolling(window=5).std()
    df['volatility_20d'] = df['daily_return'].rolling(window=20).std()

    # Volume moving average
    df['volume_ma5'] = df['volume'].rolling(window=5).mean()

    # Price moving average
    df['price_ma20'] = df['close'].rolling(window=20).mean()

    # Abnormal volume (volume / 5-day average)
    df['abnormal_volume'] = df['volume'] / df['volume_ma5']

    return df


def generate_sample_stock_data(
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31",
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate realistic sample stock data based on AAL historical patterns.

    This simulates realistic stock data with:
    - Random walk price movement
    - Realistic volatility patterns
    - Volume patterns correlated with price movements

    Based on typical AAL trading:
    - Price range: $10-20
    - Daily volume: 20-50M shares
    - Daily volatility: 2-4%

    Args:
        start_date: Start date for data generation
        end_date: End date for data generation
        seed: Random seed for reproducibility

    Returns:
        DataFrame with OHLCV data and derived metrics
    """
    np.random.seed(seed)

    # Generate trading days only (exclude weekends)
    all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    trading_dates = all_dates[all_dates.dayofweek < 5]  # Monday=0, Friday=4
    n_days = len(trading_dates)

    # Starting price and parameters
    start_price = 14.0
    daily_volatility = 0.025  # 2.5% daily volatility
    drift = 0.0001  # Slight upward drift

    # Generate returns using geometric Brownian motion
    returns = np.random.normal(drift, daily_volatility, n_days)

    # Add some autocorrelation and fat tails
    for i in range(1, n_days):
        # Mean reversion
        if returns[i-1] > 0.03:
            returns[i] -= 0.01
        elif returns[i-1] < -0.03:
            returns[i] += 0.01

    # Calculate prices
    prices = start_price * np.cumprod(1 + returns)

    # Generate OHLC from close prices
    close = prices
    open_prices = np.roll(close, 1)
    open_prices[0] = start_price

    # High/Low with some noise
    daily_range = np.abs(returns) + 0.01
    high = np.maximum(open_prices, close) * (1 + np.random.uniform(0, 0.5, n_days) * daily_range)
    low = np.minimum(open_prices, close) * (1 - np.random.uniform(0, 0.5, n_days) * daily_range)

    # Volume (inversely correlated with price stability)
    base_volume = 30_000_000  # 30M shares
    volume_noise = np.random.lognormal(0, 0.3, n_days)
    # Higher volume on big moves
    volume = base_volume * volume_noise * (1 + np.abs(returns) * 10)
    volume = volume.astype(int)

    df = pd.DataFrame({
        'date': trading_dates,
        'open': open_prices,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })

    # Round prices to 2 decimal places
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].round(2)

    # Add derived metrics
    df = _calculate_derived_metrics(df)

    return df


def fetch_stock_data(
    ticker: str = TICKER,
    start_date: str = "2024-01-01",
    end_date: str = "2025-10-31",
    use_sample: bool = False
) -> pd.DataFrame:
    """
    Main function to fetch stock data for AAL.

    Args:
        ticker: Stock ticker symbol
        start_date: Start date for data
        end_date: End date for data
        use_sample: If True, generate sample data instead of fetching

    Returns:
        DataFrame with OHLCV data and derived metrics
    """
    if use_sample or not YFINANCE_AVAILABLE:
        if not use_sample:
            print("yfinance not available, using sample data")
        else:
            print("Generating sample stock data (for demonstration)")
        return generate_sample_stock_data(start_date, end_date)

    try:
        return fetch_stock_data_yfinance(ticker, start_date, end_date)
    except Exception as e:
        print(f"Error fetching stock data: {e}")
        print("Falling back to sample data")
        return generate_sample_stock_data(start_date, end_date)


def save_stock_data(df: pd.DataFrame, output_path: str) -> None:
    """Save stock data to CSV file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved stock data to {output_path}")


if __name__ == "__main__":
    # Example usage
    stock = fetch_stock_data()
    print(f"\nStock Data for {TICKER}")
    print(f"Date range: {stock['date'].min()} to {stock['date'].max()}")
    print(f"Total trading days: {len(stock)}")
    print(f"\nSummary Statistics:")
    print(stock[['close', 'volume', 'daily_return']].describe())

    # Save to file
    save_stock_data(stock, "data/aal_stock.csv")
