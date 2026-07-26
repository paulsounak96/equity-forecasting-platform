"""fetch_prices.py — Downloads daily OHLCV equity data via yfinance.

Tickers are derived from brand_mapping.py so the set stays in sync with
whatever products are being scraped.

Writes one JSONL file per ticker to market_data/raw/prices/{TICKER}.jsonl.
Each row is an immutable snapshot keyed by date.  Re-running appends new
trading days; existing days are not overwritten (idempotent).

Usage:
    python -m pipelines.market_ingestion.fetch_prices
    python -m pipelines.market_ingestion.fetch_prices --tickers AAPL LOGI SONY
    python -m pipelines.market_ingestion.fetch_prices --lookback-days 730
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import yfinance as yf
    _HAS_YF = True
except ImportError:
    _HAS_YF = False

from pipelines.signals.resolver import supported_tickers

RAW_DIR = Path("market_data/raw/prices")
DEFAULT_LOOKBACK_DAYS = 730  # two years of history on first run


def _all_tickers() -> list[str]:
    return supported_tickers()


def _existing_dates(path: Path) -> set[str]:
    if not path.exists():
        return set()
    dates: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            d = rec.get("date")
            if d:
                dates.add(d)
    return dates


def fetch_ticker(
    ticker: str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> dict[str, int]:
    if not _HAS_YF:
        raise ImportError("yfinance is required: pip install yfinance")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{ticker}.jsonl"
    existing = _existing_dates(path)

    end_date = datetime.now(tz=timezone.utc).date()
    start_date = end_date - timedelta(days=lookback_days)

    df = yf.download(ticker, start=str(start_date), end=str(end_date), progress=False, auto_adjust=True)
    if df.empty:
        return {"ticker": ticker, "rows_added": 0}

    # yfinance returns a DataFrame; column names may be MultiIndex
    if hasattr(df.columns, "levels"):
        df.columns = df.columns.get_level_values(0)

    new_rows = 0
    with path.open("a", encoding="utf-8") as f:
        for ts, row in df.iterrows():
            date_str = str(ts)[:10]
            if date_str in existing:
                continue
            rec = {
                "ticker": ticker,
                "date": date_str,
                "open": _safe_float(row.get("Open")),
                "high": _safe_float(row.get("High")),
                "low": _safe_float(row.get("Low")),
                "close": _safe_float(row.get("Close")),
                "volume": _safe_float(row.get("Volume")),
                "fetched_at": datetime.now(tz=timezone.utc).isoformat(),
            }
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")
            new_rows += 1

    return {"ticker": ticker, "rows_added": new_rows}


def _safe_float(val) -> float | None:
    try:
        v = float(val)
        return None if math.isnan(v) else round(v, 4)
    except (TypeError, ValueError):
        return None


def run(
    tickers: list[str] | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> list[dict]:
    if tickers is None:
        tickers = _all_tickers()
    return [fetch_ticker(t, lookback_days) for t in tickers]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch daily OHLCV data via yfinance")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override ticker list")
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    args = parser.parse_args()
    results = run(tickers=args.tickers, lookback_days=args.lookback_days)
    for r in results:
        print(r)
