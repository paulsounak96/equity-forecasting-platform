"""Best-effort Yahoo Finance headlines from yfinance."""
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
            age = (now - cached_at).total_seconds()
            if (cached.get("schema_version") == 2
                    and cached.get("ticker") == ticker.upper()
                    and 0 <= age < 3600):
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
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    # Fetch from yfinance
    articles = _fetch_yfinance_news(ticker)
    source = "yfinance_news" if articles else "news_empty"

    # Cache
    if articles:
        payload = {
            "schema_version": 2,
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


def _parse_news_item(ticker: str, item: dict) -> NewsArticle | None:
    content = item.get("content") if isinstance(item.get("content"), dict) else item
    title = content.get("title")
    published = content.get("pubDate") or item.get("providerPublishTime")
    if not title or not published:
        return None

    try:
        if isinstance(published, (int, float)):
            published_at = datetime.fromtimestamp(published, tz=timezone.utc)
        else:
            published_at = datetime.fromisoformat(str(published).replace("Z", "+00:00"))
            if published_at.tzinfo is None:
                return None
        published_at = published_at.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None

    provider = content.get("provider")
    publisher = provider.get("displayName", "unknown") if isinstance(provider, dict) else content.get("publisher", "unknown")
    click = content.get("clickThroughUrl")
    url = click.get("url") if isinstance(click, dict) else content.get("canonicalUrl", {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else content.get("link")
    article_id = item.get("id") or hashlib.md5(f"{ticker}_{title}_{published_at.isoformat()}".encode()).hexdigest()[:12]
    return NewsArticle(
        article_id=str(article_id),
        title=title,
        publisher=publisher,
        published_at=published_at.isoformat(),
        ticker=ticker.upper(),
        url=url,
        related_tickers=item.get("relatedTickers", []),
    )


def _fetch_yfinance_news(ticker: str) -> list[NewsArticle]:
    """Fetch timestamped news from yfinance. Returns empty list on failure."""
    try:
        import yfinance as yf

        raw_news = yf.Ticker(ticker).news or []
        articles = [parsed for item in raw_news if (parsed := _parse_news_item(ticker, item))]

        articles.sort(key=lambda a: a.published_at)
        return articles

    except Exception as e:
        logger.warning(f"yfinance news fetch failed for {ticker}: {e}")
        return []
