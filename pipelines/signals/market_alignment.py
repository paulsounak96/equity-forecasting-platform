"""market_alignment.py — Leakage-safe alignment of cross-sectional signals with market data.

Implements the Market Alignment Procedure from plan_new.md Section 10:
  1. Determine run_cutoff_time_utc at end of scrape/parsing
  2. Map to effective_market_date (respecting market close time)
  3. Join with trailing market window features (last N trading days)
  4. Build supervised label strictly after effective_market_date

This module produces the final model-ready dataset combining:
  - Static exogenous block: alternative-data signals (from CompanySignalVector)
  - Temporal block: lagged returns, rolling volatility, volume z-scores
  - Supervised targets: return_1d, return_5d, direction_1d
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

MARKET_DATA_DIR = Path("market_data/cleaned")
US_MARKET_CLOSE = time(16, 0)  # 4:00 PM ET (simplified: no DST handling in v1)


@dataclass
class AlignedFeatureRow:
    """One model-ready row: market features + alternative features + target."""

    ticker: str
    effective_market_date: str
    horizon: str  # "1d" or "5d"

    # Market features (temporal block)
    ret_1d_lag1: float | None = None
    ret_1d_lag2: float | None = None
    ret_1d_lag3: float | None = None
    ret_1d_lag4: float | None = None
    ret_1d_lag5: float | None = None
    vol_20d: float | None = None
    volume_z_20d: float | None = None
    index_relative_strength_5d: float | None = None

    # Alternative features (static exogenous block)
    discount_prevalence: float | None = None
    median_discount_depth: float | None = None
    unavailable_share: float | None = None
    category_entropy: float | None = None
    reviews_7d_per_product: float | None = None
    reviews_30d_per_product: float | None = None
    sentiment_skew_30d: float | None = None
    image_quality_mean: float | None = None

    # Reliability
    signal_confidence_score: float | None = None

    # Targets (labels)
    target_return_1d: float | None = None
    target_return_5d: float | None = None
    target_direction_1d: int | None = None  # 1=up, 0=down


def determine_effective_market_date(
    run_cutoff_utc: datetime,
    trading_dates: list[str],
) -> str | None:
    """Determine the effective market date for signal alignment.

    Rules:
      - If run completes before market close on a trading day, use that day
      - If after close, roll to next trading day
      - Returns None if no suitable trading day found
    """
    cutoff_date_str = run_cutoff_utc.strftime("%Y-%m-%d")
    cutoff_time = run_cutoff_utc.time()

    # Approximate ET from UTC (subtract 4-5 hours; use 4 for simplicity)
    et_hour = (run_cutoff_utc.hour - 4) % 24

    if cutoff_date_str in trading_dates:
        if et_hour < 16:  # Before market close
            return cutoff_date_str
        else:
            # After close: find next trading day
            idx = trading_dates.index(cutoff_date_str)
            if idx + 1 < len(trading_dates):
                return trading_dates[idx + 1]
    else:
        # Non-trading day: find next trading day
        for td in trading_dates:
            if td > cutoff_date_str:
                return td

    return None


def load_market_data(ticker: str, market_dir: Path = MARKET_DATA_DIR) -> list[dict]:
    """Load cleaned OHLCV rows for a ticker, sorted by date."""
    path = market_dir / f"{ticker}.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return sorted(rows, key=lambda r: r["date"])


def compute_market_features(
    market_rows: list[dict],
    target_date: str,
    lookback: int = 20,
) -> dict | None:
    """Compute lagged market features for a given target date.

    Returns dict with ret_1d_lag1..lag5, vol_20d, volume_z_20d, and targets.
    Returns None if insufficient data.
    """
    dates = [r["date"] for r in market_rows]
    if target_date not in dates:
        return None

    idx = dates.index(target_date)
    if idx < lookback:
        return None

    closes = [r["close"] for r in market_rows]
    volumes = [r["volume"] for r in market_rows]

    # Compute returns
    returns = []
    for i in range(1, len(closes)):
        if closes[i - 1] and closes[i - 1] != 0:
            returns.append(closes[i] / closes[i - 1] - 1.0)
        else:
            returns.append(0.0)
    returns.insert(0, 0.0)  # first day has no return

    # Lagged returns (lag1 = yesterday's return, etc.)
    ret_lags = {}
    for lag in range(1, 6):
        lag_idx = idx - lag
        if lag_idx >= 0:
            ret_lags[f"ret_1d_lag{lag}"] = round(returns[lag_idx], 6)
        else:
            ret_lags[f"ret_1d_lag{lag}"] = None

    # 20-day volatility
    window_returns = returns[max(0, idx - 19):idx + 1]
    vol_20d = None
    if len(window_returns) >= 2:
        mean_r = sum(window_returns) / len(window_returns)
        variance = sum((x - mean_r) ** 2 for x in window_returns) / (len(window_returns) - 1)
        vol_20d = round(math.sqrt(variance), 6)

    # Volume z-score (20-day)
    window_volumes = volumes[max(0, idx - 19):idx + 1]
    volume_z_20d = None
    if len(window_volumes) >= 2:
        mean_v = sum(window_volumes) / len(window_volumes)
        var_v = sum((v - mean_v) ** 2 for v in window_volumes) / (len(window_volumes) - 1)
        std_v = math.sqrt(var_v) if var_v > 0 else 1.0
        volume_z_20d = round((volumes[idx] - mean_v) / std_v, 6) if std_v > 0 else 0.0

    # Target: next-day return
    target_1d = None
    if idx + 1 < len(closes) and closes[idx] and closes[idx] != 0:
        target_1d = round(closes[idx + 1] / closes[idx] - 1.0, 6)

    # Target: 5-day return
    target_5d = None
    if idx + 5 < len(closes) and closes[idx] and closes[idx] != 0:
        target_5d = round(closes[idx + 5] / closes[idx] - 1.0, 6)

    # Direction
    direction_1d = None
    if target_1d is not None:
        direction_1d = 1 if target_1d >= 0 else 0

    return {
        **ret_lags,
        "vol_20d": vol_20d,
        "volume_z_20d": volume_z_20d,
        "target_return_1d": target_1d,
        "target_return_5d": target_5d,
        "target_direction_1d": direction_1d,
    }


def build_aligned_row(
    signal_features: dict,
    market_features: dict,
    ticker: str,
    effective_market_date: str,
    horizon: str = "1d",
) -> dict:
    """Combine signal features and market features into one model-ready row."""
    row = {
        "ticker": ticker,
        "effective_market_date": effective_market_date,
        "horizon": horizon,
    }
    # Market features
    for key in ["ret_1d_lag1", "ret_1d_lag2", "ret_1d_lag3", "ret_1d_lag4", "ret_1d_lag5",
                "vol_20d", "volume_z_20d"]:
        row[key] = market_features.get(key)

    # Alternative features
    for key in ["discount_prevalence", "median_discount_depth", "unavailable_share",
                "category_entropy", "reviews_7d_per_product", "reviews_30d_per_product",
                "sentiment_skew_30d", "image_quality_mean", "signal_confidence_score"]:
        row[key] = signal_features.get(key)

    # Targets
    row["target_return_1d"] = market_features.get("target_return_1d")
    row["target_return_5d"] = market_features.get("target_return_5d")
    row["target_direction_1d"] = market_features.get("target_direction_1d")

    return row


def build_training_dataset(
    ticker: str,
    signal_features: dict,
    market_dir: Path = MARKET_DATA_DIR,
    lookback: int = 20,
) -> list[dict]:
    """Build a training dataset by replicating signal features across historical market dates.

    For v1 training/evaluation, we use the same cross-sectional signal snapshot
    across multiple historical dates. This simulates what the model would have
    seen if we had scraped at each date (static approximation).

    For live inference, only the current effective_market_date row is used.
    """
    market_rows = load_market_data(ticker, market_dir)
    if not market_rows:
        return []

    dataset = []
    for i in range(lookback, len(market_rows)):
        target_date = market_rows[i]["date"]
        mkt_features = compute_market_features(market_rows, target_date, lookback)
        if mkt_features is None:
            continue

        row = build_aligned_row(
            signal_features=signal_features,
            market_features=mkt_features,
            ticker=ticker,
            effective_market_date=target_date,
        )
        dataset.append(row)

    return dataset
