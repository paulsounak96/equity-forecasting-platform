"""Yahoo Finance News ingestion — headlines, publishers, timestamps.

Source: yfinance .news property (already installed).
No API key required, no CAPTCHA, no rate limit concerns.

If yfinance news fails, falls back gracefully with empty result.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class NewsArticle:
    """One news article from Yahoo Finance."""
    article_id: str
    title: str
    publisher: str
    published_at: str  # ISO datetime
    ticker: str
    url: str | None = None
    thumbnail_url: str | None = None
    related_tickers: list[str] = field(default_factory=list)


@dataclass
class NewsIngestionResult:
    """Result of news data acquisition."""
    source: str
    ticker: str
    articles_fetched: int
    articles_failed: int
    coverage_start: str | None = None
    coverage_end: str | None = None
    staleness_seconds: float = 0.0
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.articles_fetched > 0 and self.error is None


def fetch_news_signals(
    ticker: str,
    cache_dir: Path | None = None,
) -> tuple[list[NewsArticle], NewsIngestionResult]:
    """Fetch news headlines from Yahoo Finance for a ticker.

    Uses yfinance .news property. On failure, returns empty result (never crashes).
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/news")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    cache_file = cache_dir / f"{ticker.upper()}_news.json"

    # Check cache (valid for 1 hour)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if (now - cached_at).total_seconds() < 3600:
                articles = [NewsArticle(**a) for a in cached["articles"]]
                return articles, NewsIngestionResult(
                    source="news_cache",
                    ticker=ticker,
                    articles_fetched=len(articles),
                    articles_failed=0,
                    coverage_start=articles[0].published_at if articles else None,
                    coverage_end=articles[-1].published_at if articles else None,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Fetch from yfinance
    articles = _fetch_yfinance_news(ticker)
    source = "yfinance_news" if articles else "news_empty"

    # Cache
    if articles:
        payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker.upper(),
            "articles": [asdict(a) for a in articles],
        }
        try:
            cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except OSError:
            pass

    return articles, NewsIngestionResult(
        source=source,
        ticker=ticker,
        articles_fetched=len(articles),
        articles_failed=0,
        coverage_start=articles[0].published_at if articles else None,
        coverage_end=articles[-1].published_at if articles else None,
        staleness_seconds=0,
    )


def _fetch_yfinance_news(ticker: str) -> list[NewsArticle]:
    """Fetch news from yfinance. Returns empty list on failure."""
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        raw_news = t.news if hasattr(t, "news") else []

        if not raw_news:
            return []

        articles = []
        for item in raw_news:
            # yfinance news items have varying structure
            title = item.get("title", "")
            publisher = item.get("publisher", "unknown")
            link = item.get("link", None)

            # Timestamp handling
            pub_ts = item.get("providerPublishTime")
            if pub_ts:
                pub_dt = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()
            else:
                pub_dt = datetime.now(timezone.utc).isoformat()

            # Thumbnail
            thumbnail = None
            thumbnails = item.get("thumbnail", {})
            if isinstance(thumbnails, dict):
                resolutions = thumbnails.get("resolutions", [])
                if resolutions:
                    thumbnail = resolutions[0].get("url")

            # Related tickers
            related = item.get("relatedTickers", [])

            article_id = hashlib.md5(f"{ticker}_{title}_{pub_dt}".encode()).hexdigest()[:12]
            articles.append(NewsArticle(
                article_id=article_id,
                title=title,
                publisher=publisher,
                published_at=pub_dt,
                ticker=ticker.upper(),
                url=link,
                thumbnail_url=thumbnail,
                related_tickers=related if isinstance(related, list) else [],
            ))

        articles.sort(key=lambda a: a.published_at)
        return articles

    except Exception as e:
        logger.warning(f"yfinance news fetch failed for {ticker}: {e}")
        return []
