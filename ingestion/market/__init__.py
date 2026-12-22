"""Market data ingestion — OHLCV, benchmarks, volatility proxies.

Market data is the system anchor:
- Always available historically
- Clean and complete
- Cheap to acquire

Uses yfinance for equity data with caching to data/raw/.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


def _exclusive_market_end(now: datetime) -> str:
    """Exclude the current New York session until the 5 p.m. research cutoff."""
    local = now.astimezone(ZoneInfo("America/New_York"))
    end_day = local.date() + timedelta(days=1) if local.hour >= 17 else local.date()
    return end_day.isoformat()


@dataclass
class MarketSnapshot:
    """One day of market data for a ticker."""
    ticker: str
    date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int


@dataclass
class IngestionResult:
    """Result from any ingestion module. Uniform contract."""
    source: str
    ticker: str
    rows_fetched: int
    rows_failed: int
    coverage_start: str | None
    coverage_end: str | None
    staleness_seconds: float
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.rows_fetched > 0 and self.error is None


def fetch_market_data(
    ticker: str,
    lookback_days: int = 365,
    cache_dir: Path | None = None,
) -> tuple[list[MarketSnapshot], IngestionResult]:
    """Fetch OHLCV market data for a ticker.

    Returns (data, ingestion_result). On failure, data is empty list
    and ingestion_result.error is set.
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/market")
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / f"{ticker.upper()}_ohlcv.json"
    now = datetime.now(timezone.utc)
    start_date = now - timedelta(days=lookback_days)

    # Try cache first (use if < 4 hours old)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if ((now - cached_at).total_seconds() < 4 * 3600
                    and _exclusive_market_end(cached_at) == _exclusive_market_end(now)):
                snapshots = [MarketSnapshot(**row) for row in cached["data"]]
                return snapshots, IngestionResult(
                    source="market_cache",
                    ticker=ticker,
                    rows_fetched=len(snapshots),
                    rows_failed=0,
                    coverage_start=cached["data"][0]["date"] if cached["data"] else None,
                    coverage_end=cached["data"][-1]["date"] if cached["data"] else None,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError):
            pass  # Cache corrupt, re-fetch

    # Fetch from yfinance
    try:
        import yfinance as yf
        df = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=_exclusive_market_end(now),
            progress=False,
            auto_adjust=False,
        )

        if df.empty:
            return [], IngestionResult(
                source="yfinance",
                ticker=ticker,
                rows_fetched=0,
                rows_failed=0,
                coverage_start=None,
                coverage_end=None,
                staleness_seconds=0,
                error="no_data_returned",
            )

        # Handle MultiIndex columns from yfinance
        if hasattr(df.columns, 'levels'):
            df.columns = df.columns.get_level_values(0)

        snapshots = []
        for date_idx, row in df.iterrows():
            date_str = date_idx.strftime("%Y-%m-%d")
            snapshots.append(MarketSnapshot(
                ticker=ticker.upper(),
                date=date_str,
                open=float(row.get("Open", 0)),
                high=float(row.get("High", 0)),
                low=float(row.get("Low", 0)),
                close=float(row.get("Close", 0)),
                adj_close=float(row.get("Adj Close", row.get("Close", 0))),
                volume=int(row.get("Volume", 0)),
            ))

        # Cache result
        cache_payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker.upper(),
            "data": [asdict(s) for s in snapshots],
        }
        cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")

        return snapshots, IngestionResult(
            source="yfinance",
            ticker=ticker,
            rows_fetched=len(snapshots),
            rows_failed=0,
            coverage_start=snapshots[0].date if snapshots else None,
            coverage_end=snapshots[-1].date if snapshots else None,
            staleness_seconds=0,
        )

    except Exception as e:
        logger.warning(f"Market data fetch failed for {ticker}: {e}")
        return [], IngestionResult(
            source="yfinance",
            ticker=ticker,
            rows_fetched=0,
            rows_failed=1,
            coverage_start=None,
            coverage_end=None,
            staleness_seconds=0,
            error=str(e),
        )


def fetch_index_benchmark(
    index_ticker: str = "^GSPC",
    lookback_days: int = 365,
    cache_dir: Path | None = None,
) -> tuple[list[MarketSnapshot], IngestionResult]:
    """Fetch index (S&P 500 default) data for relative strength comparison."""
    return fetch_market_data(index_ticker, lookback_days, cache_dir)
