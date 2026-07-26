"""Feature aggregation — combines all feature sources into one row per (company, run, date).

Sources: market, text (Reddit+News+SEC), social (Reddit engagement), fundamentals (Finviz), vision (Finviz charts).

Aggregation rules (Section 13):
- Explicit denominators
- Minimum support guards
- No silent imputation

Missing features are passed through as None with metadata flags.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from features.market_features import FeatureMetadata, MarketFeatureBatch
from features.text_features import TextFeatureBatch
from features.social_features import SocialFeatureBatch
from features.fundamental_features import FundamentalFeatureBatch
from features.vision_features import VisionFeatureBatch


@dataclass
class AggregatedFeatureRow:
    """One fully-aggregated feature row ready for model consumption.

    Aggregation unit: company x run_timestamp x market_date
    """
    ticker: str
    run_id: str
    run_timestamp: str
    effective_market_date: str
    # Market features (always present)
    market: MarketFeatureBatch | None = None
    # Alternative data features (may be None)
    text: TextFeatureBatch | None = None
    social: SocialFeatureBatch | None = None
    fundamentals: FundamentalFeatureBatch | None = None
    vision: VisionFeatureBatch | None = None
    # Aggregate metadata
    total_sources_available: int = 0
    total_sources_with_data: int = 0
    overall_confidence: float = 0.0
    degraded_mode: bool = False
    degraded_reasons: list[str] = field(default_factory=list)

    def market_feature_dict(self) -> dict:
        """Extract market-only features for baseline model."""
        if self.market is None:
            return {}
        return self.market.to_dict()

    def alternative_feature_dict(self) -> dict:
        """Extract all alternative data features for augmented model."""
        result = {}
        if self.text:
            result.update(self.text.to_dict())
        if self.social:
            result.update(self.social.to_dict())
        if self.fundamentals:
            result.update(self.fundamentals.to_dict())
        if self.vision:
            result.update(self.vision.to_dict())
        return result

    def full_feature_dict(self) -> dict:
        """All features (market + alternative) in one dict."""
        result = self.market_feature_dict()
        result.update(self.alternative_feature_dict())
        return result


def aggregate_features(
    ticker: str,
    run_id: str,
    run_timestamp: datetime,
    effective_date: str,
    market: MarketFeatureBatch | None = None,
    text: TextFeatureBatch | None = None,
    social: SocialFeatureBatch | None = None,
    fundamentals: FundamentalFeatureBatch | None = None,
    vision: VisionFeatureBatch | None = None,
) -> AggregatedFeatureRow:
    """Aggregate all feature sources into one row.

    Computes overall confidence score from individual source reliabilities.
    Sets degraded_mode if critical data is missing.
    """
    row = AggregatedFeatureRow(
        ticker=ticker,
        run_id=run_id,
        run_timestamp=run_timestamp.isoformat(),
        effective_market_date=effective_date,
        market=market,
        text=text,
        social=social,
        fundamentals=fundamentals,
        vision=vision,
    )

    # Count sources
    sources = [market, text, social, fundamentals, vision]
    row.total_sources_available = 5
    row.total_sources_with_data = sum(
        1 for s in sources
        if s is not None and s.metadata.support_count > 0
    )

    # Compute confidence with weights
    # Market: 0.30, Text: 0.20, Social: 0.15, Fundamentals: 0.25, Vision: 0.10
    weights = [0.30, 0.20, 0.15, 0.25, 0.10]
    reliabilities = []

    for src, weight in zip(sources, weights):
        if src is not None and src.metadata.support_count > 0:
            reliabilities.append(src.metadata.source_reliability * weight)
        else:
            reliabilities.append(0.0)

    row.overall_confidence = sum(reliabilities) / sum(weights)

    # Degraded mode checks
    if market is None or market.metadata.support_count < 20:
        row.degraded_mode = True
        row.degraded_reasons.append("insufficient_market_data")

    if row.total_sources_with_data <= 1:
        row.degraded_reasons.append("single_source_only")

    # Alternative data all missing → not degraded, just baseline-only
    alt_sources = [text, social, fundamentals, vision]
    alt_available = sum(
        1 for s in alt_sources
        if s is not None and s.metadata.support_count > 0
    )
    if alt_available == 0:
        row.degraded_reasons.append("no_alternative_data")

    return row
