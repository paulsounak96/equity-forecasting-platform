"""Market features computed from prices available by the effective date."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ingestion.market import MarketSnapshot


@dataclass
class FeatureMetadata:
    """Coverage and freshness metadata accompanying a feature batch."""
    support_count: int
    missingness: dict[str, bool] = field(default_factory=dict)
    staleness_timestamp: str = ""
    source_reliability: float = 1.0
    source_name: str = ""


@dataclass
class MarketFeatureBatch:
    """Market-derived features for one ticker on one date."""
    ticker: str
    effective_date: str  # YYYY-MM-DD
    ret_1d_lag1: float | None = None
    ret_1d_lag2: float | None = None
    ret_1d_lag3: float | None = None
    ret_1d_lag4: float | None = None
    ret_1d_lag5: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None
    vol_5d: float | None = None
    vol_20d: float | None = None
    volume_z_20d: float | None = None
    relative_strength_vs_index: float | None = None
    metadata: FeatureMetadata = field(default_factory=lambda: FeatureMetadata(support_count=0))

    def to_dict(self) -> dict:
        """Convert to flat dict for model consumption."""
        return {
            "ret_1d_lag1": self.ret_1d_lag1,
            "ret_1d_lag2": self.ret_1d_lag2,
            "ret_1d_lag3": self.ret_1d_lag3,
            "ret_1d_lag4": self.ret_1d_lag4,
            "ret_1d_lag5": self.ret_1d_lag5,
            "ret_5d": self.ret_5d,
            "ret_20d": self.ret_20d,
            "vol_5d": self.vol_5d,
            "vol_20d": self.vol_20d,
            "volume_z_20d": self.volume_z_20d,
            "relative_strength_vs_index": self.relative_strength_vs_index,
        }


def compute_market_features(
    snapshots: list[MarketSnapshot],
    effective_date: str,
    index_snapshots: list[MarketSnapshot] | None = None,
) -> MarketFeatureBatch:
    """Compute market features from OHLCV data up to effective_date.

    Uses sessions through effective_date. The caller must ensure that session
    was complete and its bar was available at the forecast cutoff.
    """
    # Filter to dates <= effective_date
    valid = [s for s in snapshots if s.date <= effective_date]
    valid.sort(key=lambda s: s.date)

    batch = MarketFeatureBatch(ticker=valid[0].ticker if valid else "", effective_date=effective_date)
    missingness = {}

    if len(valid) < 6:
        missingness["insufficient_history"] = True
        batch.metadata = FeatureMetadata(
            support_count=len(valid),
            missingness=missingness,
            staleness_timestamp=datetime.now(timezone.utc).isoformat(),
            source_reliability=1.0,
            source_name="yfinance",
        )
        return batch

    closes = np.array([s.adj_close for s in valid])
    volumes = np.array([float(s.volume) for s in valid])

    if len(closes) >= 2:
        daily_returns = np.diff(np.log(closes + 1e-10))

        if len(daily_returns) >= 1:
            batch.ret_1d_lag1 = float(daily_returns[-1])
        if len(daily_returns) >= 2:
            batch.ret_1d_lag2 = float(daily_returns[-2])
        if len(daily_returns) >= 3:
            batch.ret_1d_lag3 = float(daily_returns[-3])
        if len(daily_returns) >= 4:
            batch.ret_1d_lag4 = float(daily_returns[-4])
        if len(daily_returns) >= 5:
            batch.ret_1d_lag5 = float(daily_returns[-5])

        if len(closes) >= 6:
            batch.ret_5d = float(np.log(closes[-1] / closes[-6]))
        if len(closes) >= 21:
            batch.ret_20d = float(np.log(closes[-1] / closes[-21]))

        if len(daily_returns) >= 5:
            batch.vol_5d = float(np.std(daily_returns[-5:]))
        if len(daily_returns) >= 20:
            batch.vol_20d = float(np.std(daily_returns[-20:]))

    if len(volumes) >= 20:
        vol_mean = np.mean(volumes[-20:])
        vol_std = np.std(volumes[-20:])
        if vol_std > 0:
            batch.volume_z_20d = float((volumes[-1] - vol_mean) / vol_std)
        else:
            batch.volume_z_20d = 0.0

    if index_snapshots:
        idx_valid = [s for s in index_snapshots if s.date <= effective_date]
        idx_valid.sort(key=lambda s: s.date)
        if len(idx_valid) >= 21 and len(closes) >= 21:
            idx_closes = np.array([s.adj_close for s in idx_valid])
            stock_ret_20d = np.log(closes[-1] / closes[-21])
            idx_ret_20d = np.log(idx_closes[-1] / idx_closes[-21])
            batch.relative_strength_vs_index = float(stock_ret_20d - idx_ret_20d)

    for attr in ["ret_1d_lag1", "vol_20d", "volume_z_20d"]:
        if getattr(batch, attr) is None:
            missingness[attr] = True

    batch.metadata = FeatureMetadata(
        support_count=len(valid),
        missingness=missingness,
        staleness_timestamp=datetime.now(timezone.utc).isoformat(),
        source_reliability=1.0,
        source_name="yfinance",
    )
    return batch
