"""Feature engineering layer.

Every feature batch must include (per Section 9):
- feature values
- support counts
- missingness indicators
- staleness timestamps
- source reliability score

No feature without metadata is allowed downstream.
"""
from .market_features import compute_market_features, MarketFeatureBatch
from .text_features import compute_text_features, TextFeatureBatch
from .social_features import compute_social_features, SocialFeatureBatch
from .fundamental_features import compute_fundamental_features, FundamentalFeatureBatch
from .vision_features import compute_vision_features, VisionFeatureBatch
from .aggregation import aggregate_features, AggregatedFeatureRow
