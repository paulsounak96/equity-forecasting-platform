"""sentiment_signals.py — Cross-sectional sentiment signal extraction from reviews.

Computes from one scrape batch:
  1. reviews_7d_count / reviews_30d_count — review velocity
  2. reviews_7d_per_product / reviews_30d_per_product — normalized velocity
  3. sentiment_skew_30d — polarity imbalance
  4. avg_sentiment_score_30d — mean sentiment in window
  5. sentiment_sample_size — denominator transparency

Sentiment scoring uses a lightweight rule-based approach (star_rating proxy)
for v1. Can be swapped for NLP-based sentiment in v2.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class SentimentSignals:
    """Company-level sentiment signals from one scrape batch."""

    # Review velocity
    reviews_7d_count: int = 0
    reviews_30d_count: int = 0
    reviews_7d_per_product: float | None = None
    reviews_30d_per_product: float | None = None

    # Sentiment
    sentiment_skew_30d: float | None = None
    avg_sentiment_score_30d: float | None = None
    neutral_share_30d: float | None = None
    sentiment_sample_size: int = 0

    # Flags
    review_dates_missing: bool = False
    sentiment_low_support: bool = False


def _classify_sentiment(star_rating: float) -> str:
    """Classify sentiment from star rating. v1 proxy for NLP."""
    if star_rating >= 4.0:
        return "positive"
    elif star_rating <= 2.0:
        return "negative"
    return "neutral"


def compute_sentiment_signals(
    reviews: list[dict],
    run_timestamp: datetime,
    total_products: int,
) -> SentimentSignals:
    """Compute cross-sectional sentiment signals from review dicts.

    Expected review dict keys:
        - review_date: str (ISO format) | None
        - star_rating: float | None
        - review_text: str | None (unused in v1)
    """
    signals = SentimentSignals()

    cutoff_7d = run_timestamp - timedelta(days=7)
    cutoff_30d = run_timestamp - timedelta(days=30)

    reviews_with_dates = []
    reviews_without_dates = 0

    for r in reviews:
        date_str = r.get("review_date")
        if date_str is None:
            reviews_without_dates += 1
            continue
        try:
            review_dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            # Strip timezone for comparison if run_timestamp is naive
            if review_dt.tzinfo and not run_timestamp.tzinfo:
                review_dt = review_dt.replace(tzinfo=None)
            reviews_with_dates.append((review_dt, r))
        except (ValueError, TypeError):
            reviews_without_dates += 1

    if reviews_without_dates > len(reviews_with_dates):
        signals.review_dates_missing = True

    # --- Review velocity ---
    recent_7d = [(dt, r) for dt, r in reviews_with_dates if dt >= cutoff_7d]
    recent_30d = [(dt, r) for dt, r in reviews_with_dates if dt >= cutoff_30d]

    signals.reviews_7d_count = len(recent_7d)
    signals.reviews_30d_count = len(recent_30d)

    if total_products > 0:
        signals.reviews_7d_per_product = len(recent_7d) / total_products
        signals.reviews_30d_per_product = len(recent_30d) / total_products

    # --- Sentiment scoring (using star_rating as proxy) ---
    scored_reviews = []
    for _, r in recent_30d:
        rating = r.get("star_rating")
        if rating is not None:
            scored_reviews.append(rating)

    signals.sentiment_sample_size = len(scored_reviews)

    if len(scored_reviews) < 3:
        signals.sentiment_low_support = True
    else:
        positive_count = sum(1 for s in scored_reviews if s >= 4.0)
        negative_count = sum(1 for s in scored_reviews if s <= 2.0)
        neutral_count = len(scored_reviews) - positive_count - negative_count

        signals.sentiment_skew_30d = (positive_count - negative_count) / len(scored_reviews)
        signals.avg_sentiment_score_30d = sum(scored_reviews) / len(scored_reviews)
        signals.neutral_share_30d = neutral_count / len(scored_reviews)

    return signals
