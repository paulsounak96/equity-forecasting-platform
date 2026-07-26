"""Vision features — chart pattern embeddings from Finviz chart images.

Features:
- Chart pattern embedding dispersion
- Visual trend direction score
- Embedding distance from rolling mean
- Anomaly score percentiles

Vision features default to null when chart images are unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from features.market_features import FeatureMetadata
from ingestion.vision import ChartImageRecord


@dataclass
class VisionFeatureBatch:
    """Vision-derived features from Finviz chart images."""
    ticker: str
    effective_date: str
    # Embedding-based features
    embedding_mean: float | None = None
    embedding_std: float | None = None
    embedding_norm: float | None = None
    # Trend signals (derived from embedding direction)
    visual_trend_score: float | None = None  # -1 to 1 (bearish to bullish)
    # Anomaly
    anomaly_score: float | None = None  # distance from expected pattern
    # Quality
    chart_quality: float | None = None
    chart_available: bool = False
    # Metadata (mandatory)
    metadata: FeatureMetadata = field(default_factory=lambda: FeatureMetadata(support_count=0))

    def to_dict(self) -> dict:
        return {
            "vision_embedding_mean": self.embedding_mean,
            "vision_embedding_std": self.embedding_std,
            "vision_embedding_norm": self.embedding_norm,
            "vision_trend_score": self.visual_trend_score,
            "vision_anomaly_score": self.anomaly_score,
            "vision_chart_quality": self.chart_quality,
        }


def compute_vision_features(
    chart_records: list[ChartImageRecord],
    effective_date: str,
    run_timestamp: datetime | None = None,
) -> VisionFeatureBatch:
    """Compute vision features from Finviz chart image embeddings.

    In v1, uses synthetic embeddings. V2 would run images through a CNN.
    """
    if run_timestamp is None:
        run_timestamp = datetime.now(timezone.utc)

    ticker = chart_records[0].ticker if chart_records else ""
    batch = VisionFeatureBatch(ticker=ticker, effective_date=effective_date)
    missingness = {}

    if not chart_records:
        missingness["no_charts"] = True
        batch.metadata = FeatureMetadata(
            support_count=0,
            missingness=missingness,
            staleness_timestamp=run_timestamp.isoformat(),
            source_reliability=0.0,
            source_name="finviz_chart",
        )
        return batch

    # Use the first chart record (daily chart)
    record = chart_records[0]
    batch.chart_available = True
    batch.chart_quality = record.quality_score

    if record.embedding:
        emb = np.array(record.embedding)
        batch.embedding_mean = float(np.mean(emb))
        batch.embedding_std = float(np.std(emb))
        batch.embedding_norm = float(np.linalg.norm(emb))

        # Visual trend score: sign and magnitude of first few principal components
        # Positive = bullish pattern, negative = bearish (simplified heuristic)
        batch.visual_trend_score = float(np.tanh(np.sum(emb[:8]) / 2.0))

        # Anomaly score: distance from zero (neutral) embedding
        batch.anomaly_score = float(np.abs(np.mean(emb) - 0.0) / (np.std(emb) + 1e-10))
    else:
        missingness["no_embedding"] = True

    # Reliability
    reliability = 0.6 if record.embedding else 0.3

    batch.metadata = FeatureMetadata(
        support_count=1,
        missingness=missingness,
        staleness_timestamp=run_timestamp.isoformat(),
        source_reliability=reliability,
        source_name="finviz_chart",
    )
    return batch
