"""Vision-based alternative data ingestion — Finviz chart images.

Source: Finviz chart images (daily candlestick + volume).
Chart downloads are optional; image modeling is not implemented.

Vision data is:
- Optional (system works without it)
- Daily cadence when available
- Downweighted relative to text and fundamentals
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ChartImageRecord:
    """One chart image record from Finviz."""
    image_id: str
    ticker: str
    source_url: str
    chart_type: str = "daily"  # "daily", "weekly", "intraday"
    fetched_at: str = ""
    image_bytes: bytes | None = None  # Raw image data (optional)
    embedding: list[float] | None = None  # Pre-computed embedding (optional)
    quality_score: float = 0.7  # Finviz charts are consistent quality


@dataclass
class VisionIngestionResult:
    """Result of vision data acquisition."""
    source: str
    ticker: str
    images_fetched: int
    images_failed: int
    staleness_seconds: float = 0.0
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.images_fetched > 0 and self.error is None


def fetch_vision_signals(
    ticker: str,
    cache_dir: Path | None = None,
) -> tuple[list[ChartImageRecord], VisionIngestionResult]:
    """Fetch chart images from Finviz for visual pattern analysis.

    Attempts to download the chart image. On failure, returns no records.
    Never crashes.
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/vision")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    chart_url = f"https://finviz.com/chart.ashx?t={ticker.upper()}&ty=c&ta=1&p=d"

    # Try to fetch the chart image
    image_bytes = _try_fetch_chart(chart_url)
    source = "finviz_chart" if image_bytes else "finviz_chart_unavailable"
    if image_bytes is None:
        return [], VisionIngestionResult(
            source=source, ticker=ticker, images_fetched=0, images_failed=1,
            error="chart_unavailable",
        )

    img_id = hashlib.md5(f"{ticker}_{now.strftime('%Y%m%d')}".encode()).hexdigest()[:12]
    record = ChartImageRecord(
        image_id=img_id,
        ticker=ticker.upper(),
        source_url=chart_url,
        chart_type="daily",
        fetched_at=now.isoformat(),
        image_bytes=image_bytes,
        quality_score=0.75,
    )

    return [record], VisionIngestionResult(
        source=source,
        ticker=ticker,
        images_fetched=1,
        images_failed=0,
        staleness_seconds=0,
    )


def _try_fetch_chart(url: str) -> bytes | None:
    """Attempt to download chart image. Returns None on failure."""
    try:
        import urllib.request
        import urllib.error

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 EquityForecasting/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.read()
    except Exception as e:
        logger.debug(f"Chart image fetch failed: {e}")
        return None
