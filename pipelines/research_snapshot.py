"""Build one research view without treating current source data as model history."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from features.social_features import compute_social_features
from features.text_features import compute_text_features
from ingestion.filings import fetch_filings
from ingestion.fundamentals import fetch_fundamentals
from ingestion.market import IngestionResult, MarketSnapshot, fetch_market_data
from ingestion.news import fetch_news_signals
from ingestion.reddit import fetch_reddit_signals
from models.forecasting import compare_value_forecasts
from pipelines.signals.live import run_baseline_forecast
from pipelines.signals.resolver import resolve_ticker


@dataclass
class SourceSummary:
    name: str
    status: str
    count: int = 0
    unit: str = "records"
    source: str = ""
    latest_observation: str | None = None
    fetched_at: str = ""
    cache_age_seconds: float = 0.0
    error: str | None = None
    features: dict = field(default_factory=dict)


@dataclass
class ResearchSnapshot:
    ticker: str
    company: str
    market: list[MarketSnapshot]
    market_ingestion: IngestionResult
    direction: dict
    values: object | None
    value_error: str | None
    sources: list[SourceSummary]
    fetched_at: str


def _source(name: str, unit: str, fetch, summarize, now: str) -> SourceSummary:
    try:
        records, result = fetch()
        count, latest, features = summarize(records, result)
        return SourceSummary(
            name=name,
            status="available" if result.success else "unavailable",
            count=count,
            unit=unit,
            source=result.source,
            latest_observation=latest,
            fetched_at=now,
            cache_age_seconds=getattr(result, "staleness_seconds", 0.0),
            error=result.error or (None if result.success else result.source),
            features=features,
        )
    except Exception as exc:
        return SourceSummary(name=name, status="unavailable", unit=unit, fetched_at=now, error=str(exc))


def _reddit_summary(posts, result, date: str):
    features = compute_social_features(posts, date)
    return (
        len(posts),
        max((post.created_utc for post in posts), default=None),
        {"posts/day (7d)": features.posts_per_day_7d,
         "mean post score (14d)": features.mean_score,
         "comments (7d)": features.total_comments_7d},
    )


def _news_summary(articles, result, date: str):
    features = compute_text_features(effective_date=date, news_articles=articles)
    return (
        len(articles),
        max((article.published_at for article in articles), default=None),
        {"articles": len(articles), "publishers": len({a.publisher for a in articles}),
         "keyword sentiment (-1 to 1)": features.news_sentiment_mean},
    )


def build_research_snapshot(ticker: str) -> ResearchSnapshot:
    resolved = resolve_ticker(ticker)
    if resolved is None:
        raise ValueError(f"Unsupported ticker: {ticker}")

    now = datetime.now(timezone.utc).isoformat()
    market, ingestion = fetch_market_data(resolved.ticker)
    if not ingestion.success or not market:
        raise RuntimeError(f"Market data unavailable: {ingestion.error or ingestion.source}")

    direction = run_baseline_forecast(resolved.ticker, snapshots=market)
    values = None
    value_error = None
    try:
        values = compare_value_forecasts(
            resolved.ticker,
            [row.adj_close for row in market],
            market[-1].date,
            alt_features=None,
            horizon_days=7,
        )
    except Exception as exc:
        value_error = str(exc)

    sources = [
        _source(
            "Reddit", "posts",
            lambda: fetch_reddit_signals(resolved.ticker, resolved.company),
            lambda posts, result: _reddit_summary(posts, result, now[:10]), now,
        ),
        _source(
            "Yahoo news", "articles",
            lambda: fetch_news_signals(resolved.ticker),
            lambda articles, result: _news_summary(articles, result, now[:10]), now,
        ),
        _source(
            "Finviz", "fields",
            lambda: fetch_fundamentals(resolved.ticker),
            lambda snapshot, result: (
                result.fields_fetched,
                snapshot.fetched_at if result.success else None,
                {"P/E": snapshot.pe_ratio, "PEG": snapshot.peg_ratio,
                 "insider ownership %": snapshot.insider_ownership_pct,
                 "institutional ownership %": snapshot.institutional_ownership_pct},
            ), now,
        ),
        _source(
            "SEC EDGAR", "filings",
            lambda: fetch_filings(resolved.ticker),
            lambda filings, result: (
                len(filings),
                max((filing.filed_date for filing in filings), default=None),
                {"10-K": sum(f.filing_type == "10-K" for f in filings),
                 "10-Q": sum(f.filing_type == "10-Q" for f in filings),
                 "8-K": sum(f.filing_type == "8-K" for f in filings)},
            ), now,
        ),
    ]
    return ResearchSnapshot(
        ticker=resolved.ticker, company=resolved.company, market=market,
        market_ingestion=ingestion, direction=direction, values=values,
        value_error=value_error, sources=sources, fetched_at=now,
    )
