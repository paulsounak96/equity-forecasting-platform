"""Reddit social signals ingestion via PRAW (official API).

Subreddits: r/stocks, r/wallstreetbets, r/investing, r/options
Collects: post titles, body text, upvotes, comment counts, awards.

Access: praw library, Reddit API credentials (free tier: 60 req/min).
No CAPTCHA, no anti-bot risk.

If PRAW is unavailable or credentials are missing, falls back to synthetic data.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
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

    Tries PRAW first; on failure (no credentials, import error),
    falls back to synthetic data for demonstration.
    Never crashes — returns empty result on failure.
    """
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
            if (now - cached_at).total_seconds() < 1800:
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
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Try real PRAW fetch
    posts = _try_praw_fetch(ticker, company_name, lookback_days)
    if posts is None:
        # Fallback to synthetic
        posts = _generate_synthetic_posts(ticker, company_name, lookback_days, now)
        source = "reddit_synthetic"
    else:
        source = "reddit_praw"

    # Cache result
    if posts:
        payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker.upper(),
            "subreddits": SUBREDDITS,
            "posts": [asdict(p) for p in posts],
        }
        try:
            cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except OSError:
            pass

    return posts, RedditIngestionResult(
        source=source,
        ticker=ticker,
        posts_fetched=len(posts),
        posts_failed=0,
        subreddits_queried=SUBREDDITS,
        coverage_start=posts[0].created_utc if posts else None,
        coverage_end=posts[-1].created_utc if posts else None,
        staleness_seconds=0,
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


def _generate_synthetic_posts(
    ticker: str,
    company_name: str,
    lookback_days: int,
    now: datetime,
) -> list[RedditPost]:
    """Generate synthetic Reddit posts for demonstration."""
    import numpy as np

    seed = int(hashlib.md5(f"reddit_{ticker}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    company = company_name or ticker
    templates_bullish = [
        f"${ticker} looking strong today, breakout incoming?",
        f"Just loaded up on {company} calls. Earnings gonna be 🔥",
        f"Anyone else bullish on ${ticker}? Fundamentals are solid",
        f"{company} new product launch is going to be huge",
        f"${ticker} dip buyers rewarded again. Easy money",
    ]
    templates_bearish = [
        f"${ticker} is way overvalued at these levels",
        f"Puts on {company}. Competition is eating their lunch",
        f"Why is everyone ignoring ${ticker} red flags?",
        f"{company} guidance was weak. Selling my position",
        f"${ticker} short interest is climbing for a reason",
    ]
    templates_neutral = [
        f"What's everyone's price target for ${ticker}?",
        f"{company} earnings next week. What are your plays?",
        f"${ticker} DD - looking at the balance sheet",
        f"Thoughts on {company} vs competitors?",
        f"Daily reminder to not FOMO into ${ticker}",
    ]

    n_posts = int(rng.integers(20, 60))
    posts = []

    for i in range(n_posts):
        days_ago = int(rng.integers(0, lookback_days))
        created = (now - timedelta(days=days_ago, hours=int(rng.integers(0, 24)))).isoformat()

        roll = rng.random()
        if roll < 0.4:
            title = rng.choice(templates_bullish)
            sub = rng.choice(["wallstreetbets", "stocks"])
            score = int(rng.integers(50, 2000))
        elif roll < 0.7:
            title = rng.choice(templates_neutral)
            sub = rng.choice(["stocks", "investing"])
            score = int(rng.integers(10, 500))
        else:
            title = rng.choice(templates_bearish)
            sub = rng.choice(["wallstreetbets", "stocks", "options"])
            score = int(rng.integers(20, 1000))

        post_id = hashlib.md5(f"{ticker}_{i}_{title}".encode()).hexdigest()[:10]
        posts.append(RedditPost(
            post_id=post_id,
            subreddit=sub,
            title=title,
            body=None,
            score=score,
            upvote_ratio=float(rng.uniform(0.5, 0.98)),
            num_comments=int(rng.integers(5, 500)),
            awards_count=int(rng.integers(0, 10)),
            created_utc=created,
            ticker_mentions=[ticker],
        ))

    posts.sort(key=lambda p: p.created_utc)
    return posts
