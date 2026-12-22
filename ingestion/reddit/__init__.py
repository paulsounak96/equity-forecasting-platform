"""Reddit social signals ingestion via PRAW (official API).

Subreddits: r/stocks, r/wallstreetbets, r/investing, r/options
Collects: post titles, body text, upvotes, comment counts, awards.

Access: PRAW with Reddit API credentials. Availability depends on API access.

Without API credentials or on fetch failure, returns no posts.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SUBREDDITS = ["stocks", "wallstreetbets", "investing", "options"]


@dataclass
class RedditPost:
    """One Reddit post or comment."""
    post_id: str
    subreddit: str
    title: str
    body: str | None = None
    score: int = 0
    upvote_ratio: float = 0.5
    num_comments: int = 0
    awards_count: int = 0
    created_utc: str = ""  # ISO datetime
    ticker_mentions: list[str] = field(default_factory=list)


@dataclass
class RedditIngestionResult:
    """Result of Reddit data acquisition."""
    source: str
    ticker: str
    posts_fetched: int
    posts_failed: int
    subreddits_queried: list[str] = field(default_factory=list)
    coverage_start: str | None = None
    coverage_end: str | None = None
    staleness_seconds: float = 0.0
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.posts_fetched > 0 and self.error is None


def fetch_reddit_signals(
    ticker: str,
    company_name: str = "",
    lookback_days: int = 14,
    cache_dir: Path | None = None,
) -> tuple[list[RedditPost], RedditIngestionResult]:
    """Fetch Reddit posts mentioning a ticker/company.

    Uses PRAW when credentials are available.
    Never crashes — returns empty result on failure.
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
    if cache_dir is None:
        cache_dir = Path("data/raw/reddit")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    cache_file = cache_dir / f"{ticker.upper()}_reddit.json"

    # Check cache (valid for 30 minutes)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            age = (now - cached_at).total_seconds()
            if (cached.get("source") == "reddit_praw"
                    and cached.get("ticker") == ticker.upper()
                    and cached.get("lookback_days") == lookback_days
                    and 0 <= age < 1800):
                posts = [RedditPost(**p) for p in cached["posts"]]
                return posts, RedditIngestionResult(
                    source="reddit_cache",
                    ticker=ticker,
                    posts_fetched=len(posts),
                    posts_failed=0,
                    subreddits_queried=cached.get("subreddits", SUBREDDITS),
                    coverage_start=cached["posts"][0]["created_utc"] if cached["posts"] else None,
                    coverage_end=cached["posts"][-1]["created_utc"] if cached["posts"] else None,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    # Try real PRAW fetch
    posts = _try_praw_fetch(ticker, company_name, lookback_days)
    source = "reddit_praw" if posts is not None else "reddit_unavailable"
    posts = posts or []

    # Cache result
    if posts:
        payload = {
            "fetched_at": now.isoformat(),
            "source": source,
            "ticker": ticker.upper(),
            "lookback_days": lookback_days,
            "subreddits": SUBREDDITS,
            "posts": [asdict(p) for p in posts],
        }
        try:
            cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except OSError:
            pass

    error = None
    if not posts:
        has_credentials = os.environ.get("REDDIT_CLIENT_ID") and os.environ.get("REDDIT_CLIENT_SECRET")
        error = "reddit_unavailable" if has_credentials else "reddit_credentials_missing"

    return posts, RedditIngestionResult(
        source=source,
        ticker=ticker,
        posts_fetched=len(posts),
        posts_failed=0,
        subreddits_queried=SUBREDDITS,
        coverage_start=posts[0].created_utc if posts else None,
        coverage_end=posts[-1].created_utc if posts else None,
        staleness_seconds=0,
        error=error,
    )


def _try_praw_fetch(
    ticker: str,
    company_name: str,
    lookback_days: int,
) -> list[RedditPost] | None:
    """Attempt to fetch from Reddit via PRAW. Returns None on any failure."""
    try:
        import praw  # noqa: F401
        import os

        client_id = os.environ.get("REDDIT_CLIENT_ID")
        client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
        user_agent = os.environ.get("REDDIT_USER_AGENT", "equity-forecasting:v1.0")

        if not client_id or not client_secret:
            return None

        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )

        search_terms = [f"${ticker}", ticker]
        if company_name:
            search_terms.append(company_name)
        query = " OR ".join(search_terms)

        posts: list[RedditPost] = []
        for sub_name in SUBREDDITS:
            try:
                subreddit = reddit.subreddit(sub_name)
                for submission in subreddit.search(query, sort="new", time_filter="week", limit=25):
                    posts.append(RedditPost(
                        post_id=submission.id,
                        subreddit=sub_name,
                        title=submission.title,
                        body=(submission.selftext or "")[:500],
                        score=submission.score,
                        upvote_ratio=submission.upvote_ratio,
                        num_comments=submission.num_comments,
                        awards_count=getattr(submission, "total_awards_received", 0),
                        created_utc=datetime.fromtimestamp(
                            submission.created_utc, tz=timezone.utc
                        ).isoformat(),
                        ticker_mentions=[ticker],
                    ))
            except Exception as e:
                logger.warning(f"Reddit fetch failed for r/{sub_name}: {e}")
                continue

        return posts if posts else None

    except ImportError:
        return None
    except Exception as e:
        logger.warning(f"PRAW fetch failed: {e}")
        return None
