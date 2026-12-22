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
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)
_YFINANCE_CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "yfinance_cache"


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


def _valid_snapshot(snapshot: MarketSnapshot) -> bool:
    try:
        date.fromisoformat(snapshot.date)
        prices = (snapshot.open, snapshot.high, snapshot.low, snapshot.close, snapshot.adj_close)
        return all(math.isfinite(price) and price > 0 for price in prices) and snapshot.volume >= 0
    except (TypeError, ValueError):
        return False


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
    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / f"{ticker.upper()}_ohlcv.json"
    now = datetime.now(timezone.utc)
    start_date = now - timedelta(days=lookback_days)

    # Try cache first (use if < 4 hours old)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if (0 <= (now - cached_at).total_seconds() < 4 * 3600
                    and cached.get("lookback_days", 365) == lookback_days
                    and _exclusive_market_end(cached_at) == _exclusive_market_end(now)):
                snapshots = [MarketSnapshot(**row) for row in cached["data"]]
                valid_cache = (
                    snapshots
                    and all(s.ticker.upper() == ticker.upper() and _valid_snapshot(s) for s in snapshots)
                    and all(left.date < right.date for left, right in zip(snapshots, snapshots[1:]))
                )
                if valid_cache:
                    return snapshots, IngestionResult(
                        source="market_cache",
                        ticker=ticker,
                        rows_fetched=len(snapshots),
                        rows_failed=0,
                        coverage_start=snapshots[0].date,
                        coverage_end=snapshots[-1].date,
                        staleness_seconds=(now - cached_at).total_seconds(),
                    )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
            pass  # Cache corrupt, re-fetch

    # Fetch from yfinance
    try:
        import yfinance as yf
        _YFINANCE_CACHE.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(_YFINANCE_CACHE))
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
        rows_failed = 0
        for date_idx, row in df.iterrows():
            date_str = date_idx.strftime("%Y-%m-%d")
            try:
                snapshot = MarketSnapshot(
                    ticker=ticker.upper(), date=date_str,
                    open=float(row["Open"]), high=float(row["High"]),
                    low=float(row["Low"]), close=float(row["Close"]),
                    adj_close=float(row["Adj Close"]), volume=int(row["Volume"]),
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                rows_failed += 1
                continue
            if _valid_snapshot(snapshot):
                snapshots.append(snapshot)
            else:
                rows_failed += 1

        if not snapshots:
            return [], IngestionResult(
                source="yfinance", ticker=ticker, rows_fetched=0,
                rows_failed=rows_failed, coverage_start=None, coverage_end=None,
                staleness_seconds=0, error="no_valid_price_rows",
            )

        # Cache result
        cache_payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker.upper(),
            "lookback_days": lookback_days,
            "data": [asdict(s) for s in snapshots],
        }
        try:
            cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not cache market data for %s: %s", ticker, exc)

        return snapshots, IngestionResult(
            source="yfinance",
            ticker=ticker,
            rows_fetched=len(snapshots),
            rows_failed=rows_failed,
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
