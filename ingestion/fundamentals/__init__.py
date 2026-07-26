"""Finviz fundamentals ingestion — P/E, EPS, analyst targets, insider data, charts.

Source: finviz.com (free tier).
Access: finvizfinance library or direct HTTP GET.
No API key required, mild rate limits (1-2 req/sec safe), no CAPTCHA.

If finvizfinance is unavailable, falls back to synthetic fundamentals.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class FundamentalSnapshot:
    """Point-in-time fundamental data for a ticker."""
    ticker: str
    fetched_at: str  # ISO datetime
    # Valuation
    pe_ratio: float | None = None
    forward_pe: float | None = None
    peg_ratio: float | None = None
    # Earnings
    eps_ttm: float | None = None
    eps_next_year: float | None = None
    # Analyst
    target_price: float | None = None
    analyst_recommendation: float | None = None  # 1.0 (strong buy) to 5.0 (sell)
    # Ownership
    insider_ownership_pct: float | None = None
    institutional_ownership_pct: float | None = None
    short_float_pct: float | None = None
    # Price context
    price_current: float | None = None
    week_52_high: float | None = None
    week_52_low: float | None = None
    # Chart image URL
    chart_url: str | None = None


@dataclass
class FundamentalsIngestionResult:
    """Result of fundamentals data acquisition."""
    source: str
    ticker: str
    fields_fetched: int
    fields_failed: int
    staleness_seconds: float = 0.0
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.fields_fetched > 0 and self.error is None


def fetch_fundamentals(
    ticker: str,
    cache_dir: Path | None = None,
) -> tuple[FundamentalSnapshot, FundamentalsIngestionResult]:
    """Fetch fundamental data from Finviz for a ticker.

    Tries finvizfinance library first; on failure, falls back to synthetic data.
    Never crashes.
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/fundamentals")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    cache_file = cache_dir / f"{ticker.upper()}_fundamentals.json"

    # Check cache (valid for 4 hours — fundamentals don't change often)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if (now - cached_at).total_seconds() < 4 * 3600:
                snap = FundamentalSnapshot(**{k: v for k, v in cached["data"].items()
                                             if k in FundamentalSnapshot.__dataclass_fields__})
                fields = sum(1 for v in asdict(snap).values() if v is not None) - 2  # exclude ticker, fetched_at
                return snap, FundamentalsIngestionResult(
                    source="fundamentals_cache",
                    ticker=ticker,
                    fields_fetched=fields,
                    fields_failed=0,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Try real Finviz fetch
    snapshot = _try_finviz_fetch(ticker, now)
    if snapshot is None:
        snapshot = _generate_synthetic_fundamentals(ticker, now)
        source = "fundamentals_synthetic"
    else:
        source = "finviz"

    # Cache
    payload = {
        "fetched_at": now.isoformat(),
        "ticker": ticker.upper(),
        "data": asdict(snapshot),
    }
    try:
        cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
    except OSError:
        pass

    fields = sum(1 for k, v in asdict(snapshot).items()
                 if v is not None and k not in ("ticker", "fetched_at"))

    return snapshot, FundamentalsIngestionResult(
        source=source,
        ticker=ticker,
        fields_fetched=fields,
        fields_failed=0,
        staleness_seconds=0,
    )


def _try_finviz_fetch(ticker: str, now: datetime) -> FundamentalSnapshot | None:
    """Attempt to fetch from Finviz. Returns None on failure."""
    try:
        from finvizfinance.quote import finvizfinance

        time.sleep(0.5)  # Respect rate limit
        stock = finvizfinance(ticker)
        data = stock.ticker_fundament()

        if not data:
            return None

        def safe_float(val) -> float | None:
            if val is None or val == "" or val == "-":
                return None
            try:
                s = str(val).replace("%", "").replace(",", "")
                return float(s)
            except (ValueError, TypeError):
                return None

        snapshot = FundamentalSnapshot(
            ticker=ticker.upper(),
            fetched_at=now.isoformat(),
            pe_ratio=safe_float(data.get("P/E")),
            forward_pe=safe_float(data.get("Forward P/E")),
            peg_ratio=safe_float(data.get("PEG")),
            eps_ttm=safe_float(data.get("EPS (ttm)")),
            eps_next_year=safe_float(data.get("EPS next Y")),
            target_price=safe_float(data.get("Target Price")),
            analyst_recommendation=safe_float(data.get("Recom")),
            insider_ownership_pct=safe_float(data.get("Insider Own")),
            institutional_ownership_pct=safe_float(data.get("Inst Own")),
            short_float_pct=safe_float(data.get("Short Float")),
            price_current=safe_float(data.get("Price")),
            week_52_high=safe_float(data.get("52W High")),
            week_52_low=safe_float(data.get("52W Low")),
            chart_url=f"https://finviz.com/chart.ashx?t={ticker.upper()}&ty=c&ta=1&p=d",
        )
        return snapshot

    except ImportError:
        return None
    except Exception as e:
        logger.warning(f"Finviz fetch failed for {ticker}: {e}")
        return None


def _generate_synthetic_fundamentals(ticker: str, now: datetime) -> FundamentalSnapshot:
    """Generate synthetic fundamental data for demonstration."""
    import numpy as np

    seed = int(hashlib.md5(f"fund_{ticker}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    price = float(rng.uniform(50, 400))
    eps = float(rng.uniform(2, 15))
    pe = price / eps if eps > 0 else None

    return FundamentalSnapshot(
        ticker=ticker.upper(),
        fetched_at=now.isoformat(),
        pe_ratio=round(pe, 2) if pe else None,
        forward_pe=round(pe * rng.uniform(0.8, 1.1), 2) if pe else None,
        peg_ratio=round(float(rng.uniform(0.5, 3.0)), 2),
        eps_ttm=round(eps, 2),
        eps_next_year=round(eps * float(rng.uniform(0.9, 1.3)), 2),
        target_price=round(price * float(rng.uniform(0.9, 1.3)), 2),
        analyst_recommendation=round(float(rng.uniform(1.5, 3.5)), 1),
        insider_ownership_pct=round(float(rng.uniform(0.5, 15.0)), 2),
        institutional_ownership_pct=round(float(rng.uniform(40, 90)), 2),
        short_float_pct=round(float(rng.uniform(1, 15)), 2),
        price_current=round(price, 2),
        week_52_high=round(price * float(rng.uniform(1.05, 1.4)), 2),
        week_52_low=round(price * float(rng.uniform(0.6, 0.95)), 2),
        chart_url=f"https://finviz.com/chart.ashx?t={ticker.upper()}&ty=c&ta=1&p=d",
    )
