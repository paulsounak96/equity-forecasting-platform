"""Fundamental features — Finviz numeric ratios, analyst consensus, ownership signals.

Features describe one observed snapshot. Historical use requires dated records
that were available at each forecast cutoff.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from features.market_features import FeatureMetadata
from ingestion.fundamentals import FundamentalSnapshot


@dataclass
class FundamentalFeatureBatch:
    """Fundamental features from Finviz for one ticker."""
    ticker: str
    effective_date: str
    # Valuation
    pe_ratio: float | None = None
    forward_pe_discount: float | None = None  # Forward P/E minus current P/E
    peg_ratio: float | None = None
    # Analyst consensus
    analyst_consensus_score: float | None = None  # 1-5 scale (1=strong buy)
    target_price_upside_pct: float | None = None  # (target - current) / current
    # Short interest
    short_float_pct: float | None = None
    # Ownership
    insider_ownership_pct: float | None = None
    institutional_ownership_pct: float | None = None
    # Price position
    distance_from_52w_high_pct: float | None = None
    distance_from_52w_low_pct: float | None = None
    # Metadata (mandatory)
    metadata: FeatureMetadata = field(default_factory=lambda: FeatureMetadata(support_count=0))

    def to_dict(self) -> dict:
        return {
            "fund_pe_ratio": self.pe_ratio,
            "fund_forward_pe_discount": self.forward_pe_discount,
            "fund_peg_ratio": self.peg_ratio,
            "fund_analyst_consensus": self.analyst_consensus_score,
            "fund_target_upside_pct": self.target_price_upside_pct,
            "fund_short_float_pct": self.short_float_pct,
            "fund_insider_ownership_pct": self.insider_ownership_pct,
            "fund_institutional_ownership_pct": self.institutional_ownership_pct,
            "fund_dist_52w_high_pct": self.distance_from_52w_high_pct,
            "fund_dist_52w_low_pct": self.distance_from_52w_low_pct,
        }


def compute_fundamental_features(
    snapshot: FundamentalSnapshot,
    effective_date: str,
) -> FundamentalFeatureBatch:
    """Compute fundamental features from a Finviz snapshot.

    The caller must ensure the snapshot was available by its effective date.
    """
    batch = FundamentalFeatureBatch(ticker=snapshot.ticker, effective_date=effective_date)
    missingness = {}
    fields_used = 0

    # P/E
    if snapshot.pe_ratio is not None:
        batch.pe_ratio = snapshot.pe_ratio
        fields_used += 1
    else:
        missingness["pe_ratio"] = True

    # Forward P/E discount
    if snapshot.forward_pe is not None and snapshot.pe_ratio is not None:
        batch.forward_pe_discount = snapshot.forward_pe - snapshot.pe_ratio
        fields_used += 1
    else:
        missingness["forward_pe_discount"] = True

    # PEG
    if snapshot.peg_ratio is not None:
        batch.peg_ratio = snapshot.peg_ratio
        fields_used += 1

    # Analyst consensus
    if snapshot.analyst_recommendation is not None:
        batch.analyst_consensus_score = snapshot.analyst_recommendation
        fields_used += 1

    # Target price upside
    if snapshot.target_price is not None and snapshot.price_current is not None and snapshot.price_current > 0:
        batch.target_price_upside_pct = (
            (snapshot.target_price - snapshot.price_current) / snapshot.price_current * 100
        )
        fields_used += 1

    # Short interest
    if snapshot.short_float_pct is not None:
        batch.short_float_pct = snapshot.short_float_pct
        fields_used += 1

    # Ownership
    if snapshot.insider_ownership_pct is not None:
        batch.insider_ownership_pct = snapshot.insider_ownership_pct
        fields_used += 1

    if snapshot.institutional_ownership_pct is not None:
        batch.institutional_ownership_pct = snapshot.institutional_ownership_pct
        fields_used += 1

    # 52-week position
    if snapshot.price_current and snapshot.week_52_high and snapshot.week_52_high > 0:
        batch.distance_from_52w_high_pct = (
            (snapshot.price_current - snapshot.week_52_high) / snapshot.week_52_high * 100
        )
        fields_used += 1

    if snapshot.price_current and snapshot.week_52_low and snapshot.week_52_low > 0:
        batch.distance_from_52w_low_pct = (
            (snapshot.price_current - snapshot.week_52_low) / snapshot.week_52_low * 100
        )
        fields_used += 1

    # Reliability based on fields populated
    reliability = min(1.0, fields_used / 8.0)

    batch.metadata = FeatureMetadata(
        support_count=fields_used,
        missingness=missingness,
        staleness_timestamp=snapshot.fetched_at,
        source_reliability=reliability,
        source_name="finviz",
    )
    return batch
