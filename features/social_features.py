"""Social features — Reddit engagement metrics and volume signals.

Features:
- Mention velocity (posts per day)
- Upvote-weighted sentiment
- Comment volume z-score
- Post frequency trend
- Engagement intensity (awards, high-score posts)

Distinct from text_features: these are NUMERIC engagement signals, not NLP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from features.market_features import FeatureMetadata
from ingestion.reddit import RedditPost


@dataclass
class SocialFeatureBatch:
    """Social (Reddit) engagement features for one ticker."""
    ticker: str
    effective_date: str
    # Volume signals
    posts_per_day_7d: float | None = None
    posts_per_day_14d: float | None = None
    mention_velocity_trend: float | None = None  # 7d / 14d ratio
    # Engagement signals
    mean_score: float | None = None
    median_score: float | None = None
    score_z_vs_14d: float | None = None  # recent 3d vs 14d baseline
    mean_upvote_ratio: float | None = None
    total_comments_7d: int | None = None
    comments_per_post: float | None = None
    # Intensity
    high_engagement_share: float | None = None  # % posts with score > 500
    awards_per_post: float | None = None
    # Subreddit distribution
    wsb_share: float | None = None  # % from wallstreetbets
    # Metadata (mandatory)
    metadata: FeatureMetadata = field(default_factory=lambda: FeatureMetadata(support_count=0))

    def to_dict(self) -> dict:
        return {
            "social_posts_per_day_7d": self.posts_per_day_7d,
            "social_posts_per_day_14d": self.posts_per_day_14d,
            "social_mention_velocity_trend": self.mention_velocity_trend,
            "social_mean_score": self.mean_score,
            "social_median_score": self.median_score,
            "social_score_z_vs_14d": self.score_z_vs_14d,
            "social_mean_upvote_ratio": self.mean_upvote_ratio,
            "social_total_comments_7d": self.total_comments_7d,
            "social_comments_per_post": self.comments_per_post,
            "social_high_engagement_share": self.high_engagement_share,
            "social_awards_per_post": self.awards_per_post,
            "social_wsb_share": self.wsb_share,
        }


def compute_social_features(
    posts: list[RedditPost],
    effective_date: str,
    run_timestamp: datetime | None = None,
) -> SocialFeatureBatch:
    """Compute social engagement features from Reddit posts.

    Filters posts by timestamp. Historical use also requires dated snapshots
    captured when the posts were actually available.
    """
    if run_timestamp is None:
        run_timestamp = datetime.now(timezone.utc)

    ticker = posts[0].ticker_mentions[0] if posts and posts[0].ticker_mentions else ""
    batch = SocialFeatureBatch(ticker=ticker, effective_date=effective_date)
    missingness = {}

    if not posts:
        missingness["no_posts"] = True
        batch.metadata = FeatureMetadata(
            support_count=0,
            missingness=missingness,
            staleness_timestamp=run_timestamp.isoformat(),
            source_reliability=0.0,
            source_name="reddit",
        )
        return batch

    # Parse dates and filter
    cutoff = datetime.fromisoformat(f"{effective_date}T23:59:59+00:00")
    cutoff_7d = cutoff - timedelta(days=7)
    cutoff_14d = cutoff - timedelta(days=14)

    posts_14d = []
    posts_7d = []
    posts_3d = []
    cutoff_3d = cutoff - timedelta(days=3)

    for post in posts:
        if not post.created_utc:
            continue
        try:
            created = datetime.fromisoformat(post.created_utc)
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue

        if created > cutoff:
            continue

        if created >= cutoff_14d:
            posts_14d.append(post)
        if created >= cutoff_7d:
            posts_7d.append(post)
        if created >= cutoff_3d:
            posts_3d.append(post)

    if not posts_14d:
        missingness["no_recent_posts"] = True
        batch.metadata = FeatureMetadata(
            support_count=0,
            missingness=missingness,
            staleness_timestamp=run_timestamp.isoformat(),
            source_reliability=0.0,
            source_name="reddit",
        )
        return batch

    # Volume signals
    batch.posts_per_day_14d = len(posts_14d) / 14.0
    batch.posts_per_day_7d = len(posts_7d) / 7.0
    if batch.posts_per_day_14d > 0:
        batch.mention_velocity_trend = batch.posts_per_day_7d / batch.posts_per_day_14d

    # Engagement signals
    scores_14d = np.array([p.score for p in posts_14d])
    scores_7d = np.array([p.score for p in posts_7d]) if posts_7d else np.array([])
    scores_3d = np.array([p.score for p in posts_3d]) if posts_3d else np.array([])

    batch.mean_score = float(np.mean(scores_14d))
    batch.median_score = float(np.median(scores_14d))

    # Z-score: recent 3d mean vs 14d baseline
    if len(scores_3d) >= 2 and np.std(scores_14d) > 0:
        batch.score_z_vs_14d = float(
            (np.mean(scores_3d) - np.mean(scores_14d)) / np.std(scores_14d)
        )

    # Upvote ratios
    ratios = [p.upvote_ratio for p in posts_14d if p.upvote_ratio > 0]
    if ratios:
        batch.mean_upvote_ratio = float(np.mean(ratios))

    # Comments
    comments_7d = [p.num_comments for p in posts_7d]
    batch.total_comments_7d = sum(comments_7d) if comments_7d else 0
    if posts_14d:
        batch.comments_per_post = float(np.mean([p.num_comments for p in posts_14d]))

    # High engagement share (score > 500)
    batch.high_engagement_share = float(np.mean(scores_14d > 500))

    # Awards
    awards = [p.awards_count for p in posts_14d]
    batch.awards_per_post = float(np.mean(awards)) if awards else 0.0

    # WSB share
    wsb_count = sum(1 for p in posts_14d if p.subreddit == "wallstreetbets")
    batch.wsb_share = wsb_count / len(posts_14d)

    # Reliability based on post count
    reliability = min(1.0, len(posts_14d) / 30.0)

    batch.metadata = FeatureMetadata(
        support_count=len(posts_14d),
        missingness=missingness,
        staleness_timestamp=run_timestamp.isoformat(),
        source_reliability=reliability,
        source_name="reddit",
    )
    return batch
