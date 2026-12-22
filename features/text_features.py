"""Text features — sentiment, polarity, topic signals from multiple text sources.

Sources: Reddit posts, Yahoo Finance News, SEC EDGAR filings.

Features:
- Sentiment mean and variance (aggregated across sources)
- Polarity skew
- Source-specific sentiment (reddit, news, sec)
- Recency-weighted sentiment
- Publisher/source diversity

Must include: document count (per source), time coverage, source identifier.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from features.market_features import FeatureMetadata


@dataclass
class TextFeatureBatch:
    """Text-derived features for one ticker (multi-source)."""
    ticker: str
    effective_date: str
    # Aggregate sentiment
    sentiment_mean: float | None = None
    sentiment_variance: float | None = None
    polarity_skew: float | None = None
    recency_weighted_sentiment: float | None = None
    # Per-source sentiment
    reddit_sentiment_mean: float | None = None
    news_sentiment_mean: float | None = None
    sec_sentiment_mean: float | None = None
    # Volume
    document_count_7d: int = 0
    document_count_30d: int = 0
    reddit_doc_count: int = 0
    news_doc_count: int = 0
    sec_doc_count: int = 0
    sec_10k_count_30d: int = 0
    sec_10q_count_30d: int = 0
    sec_8k_count_30d: int = 0
    sec_days_since_latest: float | None = None
    # Source diversity
    source_diversity: float | None = None
    # News-specific
    news_volume_per_day: float | None = None
    publisher_diversity: float | None = None
    # Metadata (mandatory)
    metadata: FeatureMetadata = field(default_factory=lambda: FeatureMetadata(support_count=0))

    def to_dict(self) -> dict:
        return {
            "text_sentiment_mean": self.sentiment_mean,
            "text_sentiment_variance": self.sentiment_variance,
            "text_polarity_skew": self.polarity_skew,
            "text_recency_weighted_sentiment": self.recency_weighted_sentiment,
            "text_reddit_sentiment": self.reddit_sentiment_mean,
            "text_news_sentiment": self.news_sentiment_mean,
            "text_sec_sentiment": self.sec_sentiment_mean,
            "text_document_count_7d": self.document_count_7d,
            "text_document_count_30d": self.document_count_30d,
            "text_reddit_doc_count": self.reddit_doc_count,
            "text_news_doc_count": self.news_doc_count,
            "text_sec_doc_count": self.sec_doc_count,
            "text_sec_10k_count_30d": self.sec_10k_count_30d,
            "text_sec_10q_count_30d": self.sec_10q_count_30d,
            "text_sec_8k_count_30d": self.sec_8k_count_30d,
            "text_sec_days_since_latest": self.sec_days_since_latest,
            "text_source_diversity": self.source_diversity,
            "text_news_volume_per_day": self.news_volume_per_day,
            "text_publisher_diversity": self.publisher_diversity,
        }


def _score_sentiment(title: str) -> float:
    """Rule-based sentiment scoring from headline text.

    Returns score in [-1, 1].
    V1 uses keyword matching. V2 would use a proper NLP model.
    """
    title_lower = title.lower()

    positive_keywords = [
        "beat", "strong", "grows", "surge", "upgrade", "buy",
        "expansion", "innovation", "promise", "partnership", "record",
    ]
    negative_keywords = [
        "miss", "downgrade", "disrupt", "complaint", "scrutiny",
        "loss", "decline", "concern", "risk", "fail", "weak",
    ]

    pos_count = sum(1 for k in positive_keywords if k in title_lower)
    neg_count = sum(1 for k in negative_keywords if k in title_lower)

    if pos_count + neg_count == 0:
        return 0.0  # Neutral
    return (pos_count - neg_count) / (pos_count + neg_count)


def compute_text_features(
    documents: list | None = None,
    effective_date: str = "",
    run_timestamp: datetime | None = None,
    *,
    reddit_posts: list | None = None,
    news_articles: list | None = None,
    filing_records: list | None = None,
) -> TextFeatureBatch:
    """Compute text features from multiple sources.

    Accepts:
    - documents: legacy TextDocument list (backward compat)
    - reddit_posts: list of RedditPost
    - news_articles: list of NewsArticle
    - filing_records: list of FilingRecord

    Filters by publication date. Historical use also requires a stored snapshot
    captured when each document was available; live data alone is insufficient.
    """
    if run_timestamp is None:
        run_timestamp = datetime.now(timezone.utc)

    # Unify all text into (title, published_at, source_label) tuples
    unified: list[tuple[str, str | None, str]] = []

    # Legacy TextDocument support
    if documents:
        for doc in documents:
            unified.append((doc.title, doc.published_at, doc.source))

    # Reddit posts
    if reddit_posts:
        for post in reddit_posts:
            unified.append((post.title, post.created_utc, "reddit"))

    # News articles
    if news_articles:
        for article in news_articles:
            unified.append((article.title, article.published_at, "news"))

    # SEC filing titles are generated form labels, not filing prose.
    if filing_records:
        for filing in filing_records:
            text = filing.risk_factors_excerpt or filing.mda_excerpt
            unified.append((text, filing.filed_date, "sec"))

    ticker = ""
    if documents and documents[0].ticker:
        ticker = documents[0].ticker
    elif reddit_posts and reddit_posts[0].ticker_mentions:
        ticker = reddit_posts[0].ticker_mentions[0]
    elif news_articles:
        ticker = news_articles[0].ticker
    elif filing_records:
        ticker = filing_records[0].ticker

    batch = TextFeatureBatch(ticker=ticker, effective_date=effective_date)
    missingness = {}

    if not unified:
        missingness["no_documents"] = True
        batch.metadata = FeatureMetadata(
            support_count=0,
            missingness=missingness,
            staleness_timestamp=run_timestamp.isoformat(),
            source_reliability=0.0,
            source_name="text_multi_source",
        )
        return batch

    # Filter to documents before effective_date
    cutoff = datetime.fromisoformat(f"{effective_date}T23:59:59+00:00")
    cutoff_7d = cutoff - timedelta(days=7)
    cutoff_30d = cutoff - timedelta(days=30)

    if filing_records:
        if not any(f.risk_factors_excerpt or f.mda_excerpt for f in filing_records):
            missingness["no_filing_text"] = True
        eligible = []
        for filing in filing_records:
            try:
                filed = datetime.fromisoformat(filing.filed_date).replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                continue
            if filed <= cutoff:
                eligible.append((filing, filed))
        recent = [filing for filing, filed in eligible if filed >= cutoff_30d]
        batch.sec_10k_count_30d = sum(f.filing_type == "10-K" for f in recent)
        batch.sec_10q_count_30d = sum(f.filing_type == "10-Q" for f in recent)
        batch.sec_8k_count_30d = sum(f.filing_type == "8-K" for f in recent)
        if eligible:
            batch.sec_days_since_latest = round(
                (cutoff - max(filed for _, filed in eligible)).total_seconds() / 86400, 2
            )

    scored_docs: list[tuple[float, float, str]] = []  # (score, days_since, source)
    docs_7d = []
    docs_30d = []

    for title, pub_at, source_label in unified:
        if pub_at is None:
            continue
        try:
            # Handle both datetime and date-only strings
            if len(pub_at) == 10:  # YYYY-MM-DD
                pub_dt = datetime.fromisoformat(f"{pub_at}T12:00:00+00:00")
            else:
                pub_dt = datetime.fromisoformat(pub_at)
            if pub_dt.tzinfo is None:
                pub_dt = pub_dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        if pub_dt > cutoff:
            continue  # Leakage protection

        score = _score_sentiment(title) if title else None
        days_since = (cutoff - pub_dt).total_seconds() / 86400.0
        if score is not None:
            scored_docs.append((score, days_since, source_label))

        if pub_dt >= cutoff_7d:
            docs_7d.append((score, days_since, source_label))
        if pub_dt >= cutoff_30d:
            docs_30d.append((score, days_since, source_label))

    batch.document_count_7d = len(docs_7d)
    batch.document_count_30d = len(docs_30d)

    # Per-source counts
    batch.reddit_doc_count = sum(1 for _, _, s in docs_30d if s == "reddit")
    batch.news_doc_count = sum(1 for _, _, s in docs_30d if s == "news")
    batch.sec_doc_count = sum(1 for _, _, s in docs_30d if s == "sec")

    sentiment_docs = [(s, d, src) for s, d, src in docs_30d if s is not None]
    if len(sentiment_docs) >= 3:
        scores_30d = np.array([s for s, _, _ in sentiment_docs])

        batch.sentiment_mean = float(np.mean(scores_30d))
        batch.sentiment_variance = float(np.var(scores_30d))

        # Polarity skew
        pos_count = np.sum(scores_30d > 0.1)
        neg_count = np.sum(scores_30d < -0.1)
        total = len(scores_30d)
        batch.polarity_skew = float((pos_count - neg_count) / total)

        # Recency-weighted sentiment (exponential decay, half-life = 7 days)
        half_life = 7.0
        weights = np.exp(-np.log(2) * np.array([d for _, d, _ in sentiment_docs]) / half_life)
        if weights.sum() > 0:
            batch.recency_weighted_sentiment = float(np.average(scores_30d, weights=weights))

        # Per-source sentiment
        reddit_scores = [s for s, _, src in sentiment_docs if src == "reddit"]
        news_scores = [s for s, _, src in sentiment_docs if src == "news"]
        sec_scores = [s for s, _, src in sentiment_docs if src == "sec"]

        if reddit_scores:
            batch.reddit_sentiment_mean = float(np.mean(reddit_scores))
        if news_scores:
            batch.news_sentiment_mean = float(np.mean(news_scores))
        if sec_scores:
            batch.sec_sentiment_mean = float(np.mean(sec_scores))

        # Source diversity (Shannon entropy over source labels)
        source_labels = [src for _, _, src in docs_30d]
        unique_sources = set(source_labels)
        if len(unique_sources) > 1:
            probs = np.array([source_labels.count(s) / len(source_labels) for s in unique_sources])
            entropy = -np.sum(probs * np.log2(probs + 1e-10))
            max_entropy = np.log2(len(unique_sources))
            batch.source_diversity = float(entropy / max_entropy) if max_entropy > 0 else 0.0

        # News volume per day
        if batch.news_doc_count > 0:
            batch.news_volume_per_day = batch.news_doc_count / 30.0

        # Publisher diversity (count unique news sources)
        if news_articles:
            publishers = set(a.publisher for a in news_articles)
            if len(publishers) > 1:
                batch.publisher_diversity = float(len(publishers)) / max(batch.news_doc_count, 1)
    else:
        missingness["insufficient_documents_30d"] = True

    # Reliability based on document count
    reliability = min(1.0, len(docs_30d) / 20.0)

    batch.metadata = FeatureMetadata(
        support_count=len(docs_30d),
        missingness=missingness,
        staleness_timestamp=run_timestamp.isoformat(),
        source_reliability=reliability,
        source_name="text_multi_source",
    )
    return batch
