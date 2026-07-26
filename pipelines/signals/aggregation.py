"""aggregation.py — Aggregates product-level signals into one company vector per run.

This is the core aggregation boundary for the new plan:
  - Input: scraped products + reviews for one company/ticker
  - Output: a single CompanySignalVector with all cross-sectional features,
    reliability metadata, and confidence scoring.

The output is the static exogenous block that gets joined with market features.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .demand_signals import DemandSignals, compute_demand_signals
from .sentiment_signals import SentimentSignals, compute_sentiment_signals
from .vision_signals import VisionSignals, compute_vision_signals


@dataclass
class SignalReliability:
    """Metadata about signal quality and coverage."""

    total_products_scraped: int = 0
    total_reviews_scraped: int = 0
    scrape_coverage_rate: float = 0.0  # successful / attempted
    signal_confidence_score: float = 0.0  # [0, 1] composite
    missing_flags: dict = field(default_factory=dict)


@dataclass
class CompanySignalVector:
    """Complete company-level signal vector from one scrape batch."""

    ticker: str = ""
    run_id: str = ""
    run_timestamp: str = ""
    effective_market_date: str = ""

    # Demand signals
    discount_prevalence: float | None = None
    median_discount_depth: float | None = None
    unavailable_share: float | None = None
    active_category_count: int = 0
    normalized_entropy_over_categories: float | None = None
    top_category_share: float | None = None

    # Sentiment signals
    reviews_7d_per_product: float | None = None
    reviews_30d_per_product: float | None = None
    sentiment_skew_30d: float | None = None
    avg_sentiment_score_30d: float | None = None

    # Vision signals
    image_quality_mean: float | None = None
    low_quality_share: float | None = None
    image_count_median: float | None = None

    # Reliability metadata
    reliability: SignalReliability = field(default_factory=SignalReliability)


def compute_confidence_score(
    demand: DemandSignals,
    sentiment: SentimentSignals,
    vision: VisionSignals,
    scrape_coverage_rate: float,
) -> float:
    """Compute composite confidence score in [0, 1].

    Factors:
      - scrape coverage rate (weight 0.3)
      - discount support (weight 0.2)
      - sentiment support (weight 0.2)
      - vision support (weight 0.1)
      - no low-support flags (weight 0.2)
    """
    score = 0.0

    # Coverage contribution
    score += 0.3 * min(scrape_coverage_rate, 1.0)

    # Discount support
    if not demand.discount_low_support and demand.discount_support_count >= 5:
        score += 0.2
    elif demand.discount_support_count >= 3:
        score += 0.1

    # Sentiment support
    if not sentiment.sentiment_low_support and sentiment.sentiment_sample_size >= 10:
        score += 0.2
    elif sentiment.sentiment_sample_size >= 3:
        score += 0.1

    # Vision support
    if not vision.vision_low_support and vision.vision_support_count >= 5:
        score += 0.1
    elif vision.vision_support_count >= 2:
        score += 0.05

    # No low-support flags bonus
    flags = [demand.discount_low_support, demand.availability_low_support,
             sentiment.sentiment_low_support, vision.vision_low_support]
    clean_ratio = sum(1 for f in flags if not f) / len(flags)
    score += 0.2 * clean_ratio

    return round(min(score, 1.0), 4)


def aggregate_company_signals(
    ticker: str,
    run_id: str,
    run_timestamp: datetime,
    effective_market_date: str,
    products: list[dict],
    reviews: list[dict],
    scrape_attempted: int = 0,
    scrape_succeeded: int = 0,
) -> CompanySignalVector:
    """Aggregate raw product and review data into a single company signal vector.

    Args:
        ticker: Stock ticker symbol
        run_id: Unique run identifier
        run_timestamp: When the scrape batch completed
        effective_market_date: Trading day this vector is aligned to
        products: List of parsed product dicts
        reviews: List of parsed review dicts
        scrape_attempted: Total URLs attempted
        scrape_succeeded: Successfully scraped URLs
    """
    # Compute component signals
    demand = compute_demand_signals(products)
    sentiment = compute_sentiment_signals(reviews, run_timestamp, demand.total_products)
    vision = compute_vision_signals(products)

    # Compute coverage
    coverage = scrape_succeeded / scrape_attempted if scrape_attempted > 0 else 0.0

    # Compute confidence
    confidence = compute_confidence_score(demand, sentiment, vision, coverage)

    # Build missing flags
    missing_flags = {
        "discount_missing": demand.discount_low_support,
        "availability_missing": demand.availability_low_support,
        "sentiment_missing": sentiment.sentiment_low_support,
        "review_dates_missing": sentiment.review_dates_missing,
        "vision_missing": vision.vision_low_support,
    }

    reliability = SignalReliability(
        total_products_scraped=len(products),
        total_reviews_scraped=len(reviews),
        scrape_coverage_rate=round(coverage, 4),
        signal_confidence_score=confidence,
        missing_flags=missing_flags,
    )

    return CompanySignalVector(
        ticker=ticker,
        run_id=run_id,
        run_timestamp=run_timestamp.isoformat(),
        effective_market_date=effective_market_date,
        # Demand
        discount_prevalence=demand.discount_prevalence,
        median_discount_depth=demand.median_discount_depth,
        unavailable_share=demand.unavailable_share,
        active_category_count=demand.active_category_count,
        normalized_entropy_over_categories=demand.normalized_entropy_over_categories,
        top_category_share=demand.top_category_share,
        # Sentiment
        reviews_7d_per_product=sentiment.reviews_7d_per_product,
        reviews_30d_per_product=sentiment.reviews_30d_per_product,
        sentiment_skew_30d=sentiment.sentiment_skew_30d,
        avg_sentiment_score_30d=sentiment.avg_sentiment_score_30d,
        # Vision
        image_quality_mean=vision.image_quality_mean,
        low_quality_share=vision.low_quality_share,
        image_count_median=vision.image_count_median,
        # Reliability
        reliability=reliability,
    )


def save_signal_vector(vector: CompanySignalVector, output_dir: Path) -> Path:
    """Save signal vector to JSON file and return path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{vector.ticker}_{vector.run_id}.json"
    path = output_dir / filename
    data = asdict(vector)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def signal_vector_to_feature_row(vector: CompanySignalVector) -> dict:
    """Convert signal vector to a flat feature dict for model input."""
    return {
        "ticker": vector.ticker,
        "effective_market_date": vector.effective_market_date,
        "run_id": vector.run_id,
        # Alternative features (static exogenous block)
        "discount_prevalence": vector.discount_prevalence,
        "median_discount_depth": vector.median_discount_depth,
        "unavailable_share": vector.unavailable_share,
        "category_entropy": vector.normalized_entropy_over_categories,
        "top_category_share": vector.top_category_share,
        "reviews_7d_per_product": vector.reviews_7d_per_product,
        "reviews_30d_per_product": vector.reviews_30d_per_product,
        "sentiment_skew_30d": vector.sentiment_skew_30d,
        "image_quality_mean": vector.image_quality_mean,
        # Reliability
        "signal_confidence_score": vector.reliability.signal_confidence_score,
        "scrape_coverage_rate": vector.reliability.scrape_coverage_rate,
    }
