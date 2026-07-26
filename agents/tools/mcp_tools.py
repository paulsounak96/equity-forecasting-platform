"""MCP Tool Layer — structured tool interface for the analyst agent.

Section 21: Each capability is exposed as a tool.
All tools:
- Return structured outputs
- Include metadata
- Never raise raw exceptions

Tools:
- get_market_features
- get_reddit_signals
- get_news_signals
- get_fundamental_signals
- get_filing_signals
- get_signal_coverage
- run_baseline_forecast
- run_augmented_forecast
- compare_forecasts
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def get_market_features(ticker: str) -> dict:
    """Tool: Retrieve market features for a ticker.

    Returns structured dict with features + metadata.
    Never raises — returns error in output.
    """
    try:
        from ingestion.market import fetch_market_data
        from features.market_features import compute_market_features as compute_mkt

        snapshots, ingestion = fetch_market_data(ticker)
        if not ingestion.success:
            return {
                "success": False,
                "error": ingestion.error or "no_data",
                "ticker": ticker,
                "features": {},
                "metadata": {"support_count": 0},
            }

        effective_date = snapshots[-1].date if snapshots else ""
        batch = compute_mkt(snapshots, effective_date)

        return {
            "success": True,
            "ticker": ticker,
            "effective_date": effective_date,
            "features": batch.to_dict(),
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
                "missingness": batch.metadata.missingness,
            },
        }
    except Exception as e:
        logger.error(f"get_market_features failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_reddit_signals(ticker: str, company_name: str = "") -> dict:
    """Tool: Retrieve Reddit social signals for a ticker."""
    try:
        from ingestion.reddit import fetch_reddit_signals
        from features.social_features import compute_social_features

        posts, ingestion = fetch_reddit_signals(ticker, company_name or ticker)
        if not ingestion.success:
            return {
                "success": False,
                "error": ingestion.error or "no_posts",
                "ticker": ticker,
                "features": {},
                "metadata": {"support_count": 0},
            }

        effective_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        batch = compute_social_features(posts, effective_date)

        return {
            "success": True,
            "ticker": ticker,
            "features": batch.to_dict(),
            "post_count": ingestion.posts_fetched,
            "source": ingestion.source,
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
                "missingness": batch.metadata.missingness,
            },
        }
    except Exception as e:
        logger.error(f"get_reddit_signals failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_news_signals(ticker: str) -> dict:
    """Tool: Retrieve Yahoo Finance news signals for a ticker."""
    try:
        from ingestion.news import fetch_news_signals
        from features.text_features import compute_text_features

        articles, ingestion = fetch_news_signals(ticker)
        if not ingestion.success:
            return {
                "success": False,
                "error": ingestion.error or "no_articles",
                "ticker": ticker,
                "features": {},
                "metadata": {"support_count": 0},
            }

        effective_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        batch = compute_text_features(
            effective_date=effective_date,
            news_articles=articles,
        )

        return {
            "success": True,
            "ticker": ticker,
            "features": batch.to_dict(),
            "article_count": ingestion.articles_fetched,
            "source": ingestion.source,
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
            },
        }
    except Exception as e:
        logger.error(f"get_news_signals failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_fundamental_signals(ticker: str) -> dict:
    """Tool: Retrieve Finviz fundamental signals for a ticker."""
    try:
        from ingestion.fundamentals import fetch_fundamentals
        from features.fundamental_features import compute_fundamental_features

        snapshot, ingestion = fetch_fundamentals(ticker)
        if not ingestion.success:
            return {
                "success": False,
                "error": ingestion.error or "no_fundamentals",
                "ticker": ticker,
                "features": {},
                "metadata": {"support_count": 0},
            }

        effective_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        batch = compute_fundamental_features(snapshot, effective_date)

        return {
            "success": True,
            "ticker": ticker,
            "features": batch.to_dict(),
            "fields_fetched": ingestion.fields_fetched,
            "source": ingestion.source,
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
            },
        }
    except Exception as e:
        logger.error(f"get_fundamental_signals failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_filing_signals(ticker: str) -> dict:
    """Tool: Retrieve SEC EDGAR filing signals for a ticker."""
    try:
        from ingestion.filings import fetch_filings
        from features.text_features import compute_text_features

        filings, ingestion = fetch_filings(ticker)
        if not ingestion.success:
            return {
                "success": False,
                "error": ingestion.error or "no_filings",
                "ticker": ticker,
                "features": {},
                "metadata": {"support_count": 0},
            }

        effective_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        batch = compute_text_features(
            effective_date=effective_date,
            filing_records=filings,
        )

        return {
            "success": True,
            "ticker": ticker,
            "features": batch.to_dict(),
            "filings_count": ingestion.filings_fetched,
            "source": ingestion.source,
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
            },
        }
    except Exception as e:
        logger.error(f"get_filing_signals failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_text_signals(ticker: str, company_name: str = "") -> dict:
    """Tool: Combined text signals from all sources (Reddit + News + SEC).

    Backward-compatible interface used by augmented forecast.
    """
    try:
        from ingestion.reddit import fetch_reddit_signals
        from ingestion.news import fetch_news_signals
        from ingestion.filings import fetch_filings
        from features.text_features import compute_text_features

        reddit_posts, _ = fetch_reddit_signals(ticker, company_name or ticker)
        news_articles, _ = fetch_news_signals(ticker)
        filing_records, _ = fetch_filings(ticker)

        effective_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        batch = compute_text_features(
            effective_date=effective_date,
            reddit_posts=reddit_posts if reddit_posts else None,
            news_articles=news_articles if news_articles else None,
            filing_records=filing_records if filing_records else None,
        )

        return {
            "success": batch.metadata.support_count > 0,
            "ticker": ticker,
            "features": batch.to_dict(),
            "document_count": batch.document_count_30d,
            "metadata": {
                "support_count": batch.metadata.support_count,
                "source_reliability": batch.metadata.source_reliability,
                "missingness": batch.metadata.missingness,
            },
        }
    except Exception as e:
        logger.error(f"get_text_signals failed: {e}")
        return {"success": False, "error": str(e), "ticker": ticker, "features": {}, "metadata": {}}


def get_signal_coverage(ticker: str) -> dict:
    """Tool: Assess overall signal coverage for a ticker.

    Returns which data sources are available and overall coverage score.
    """
    try:
        from pipelines.signals.resolver import resolve_ticker

        resolved = resolve_ticker(ticker)
        if not resolved:
            return {
                "ticker": ticker,
                "overall_coverage": 0.0,
                "sources_available": 0,
                "source_details": {},
                "error": "ticker_not_resolved",
            }

        sources = {}

        # Market (always assumed available)
        sources["market"] = {"available": True, "reliability": 1.0}

        # Reddit
        reddit_result = get_reddit_signals(ticker, resolved.company)
        sources["reddit"] = {
            "available": reddit_result["success"],
            "reliability": reddit_result.get("metadata", {}).get("source_reliability", 0),
        }

        # News
        news_result = get_news_signals(ticker)
        sources["news"] = {
            "available": news_result["success"],
            "reliability": news_result.get("metadata", {}).get("source_reliability", 0),
        }

        # Fundamentals
        fund_result = get_fundamental_signals(ticker)
        sources["fundamentals"] = {
            "available": fund_result["success"],
            "reliability": fund_result.get("metadata", {}).get("source_reliability", 0),
        }

        # Filings
        filing_result = get_filing_signals(ticker)
        sources["filings"] = {
            "available": filing_result["success"],
            "reliability": filing_result.get("metadata", {}).get("source_reliability", 0),
        }

        # Vision
        sources["vision"] = {"available": True, "reliability": 0.6}

        available_count = sum(1 for s in sources.values() if s["available"])
        overall = available_count / len(sources)

        return {
            "ticker": ticker,
            "overall_coverage": overall,
            "sources_available": available_count,
            "source_details": sources,
        }
    except Exception as e:
        logger.error(f"get_signal_coverage failed: {e}")
        return {"ticker": ticker, "overall_coverage": 0.0, "sources_available": 0, "error": str(e)}


def run_baseline_forecast(ticker: str) -> dict:
    """Tool: Run baseline (market-only) forecast.

    Returns prediction direction and probability.
    """
    try:
        from ingestion.market import fetch_market_data
        from features.market_features import compute_market_features as compute_mkt

        snapshots, ingestion = fetch_market_data(ticker)
        if not snapshots or len(snapshots) < 60:
            return {
                "success": False,
                "ticker": ticker,
                "direction": "uncertain",
                "probability_up": 0.5,
                "error": "insufficient_market_history",
            }

        # Build feature matrix from historical data
        closes = np.array([s.adj_close for s in snapshots])
        returns = np.diff(np.log(closes + 1e-10))

        if len(returns) < 60:
            return {
                "success": False, "ticker": ticker,
                "direction": "uncertain", "probability_up": 0.5,
                "error": "insufficient_returns",
            }

        # Build rolling features and target
        X_rows, y_rows = _build_rolling_dataset(returns, window=5)
        if len(X_rows) < 30:
            return {
                "success": False, "ticker": ticker,
                "direction": "uncertain", "probability_up": 0.5,
                "error": "insufficient_training_data",
            }

        from models.baselines import train_logistic_regression, predict_logistic_regression, normalize_features

        X = np.array(X_rows)
        y = np.array(y_rows)

        # Train on all but last row, predict last
        X_train, X_test = X[:-1], X[-1:]
        y_train = y[:-1]
        X_train_n, X_test_n = normalize_features(X_train, X_test)

        weights = train_logistic_regression(X_train_n, y_train)
        _, probs = predict_logistic_regression(X_test_n, weights)
        p_up = float(probs[0])

        return {
            "success": True,
            "ticker": ticker,
            "direction": "up" if p_up >= 0.5 else "down",
            "probability_up": round(p_up, 4),
            "model": "logistic_regression_market",
            "n_training_samples": len(y_train),
        }
    except Exception as e:
        logger.error(f"run_baseline_forecast failed: {e}")
        return {"success": False, "ticker": ticker, "direction": "uncertain", "probability_up": 0.5, "error": str(e)}


def run_augmented_forecast(ticker: str) -> dict:
    """Tool: Run augmented (market + alternative data) forecast."""
    try:
        from ingestion.market import fetch_market_data
        from pipelines.signals.resolver import resolve_ticker

        resolved = resolve_ticker(ticker)
        if not resolved:
            return {"success": False, "ticker": ticker, "direction": "uncertain",
                    "probability_up": 0.5, "error": "ticker_not_resolved"}

        snapshots, _ = fetch_market_data(ticker)
        if not snapshots or len(snapshots) < 60:
            return {"success": False, "ticker": ticker, "direction": "uncertain",
                    "probability_up": 0.5, "error": "insufficient_market_data"}

        # Get text features as extra signals
        text_result = get_text_signals(ticker, resolved.company)
        text_features = text_result.get("features", {})

        # Build augmented dataset
        closes = np.array([s.adj_close for s in snapshots])
        returns = np.diff(np.log(closes + 1e-10))

        X_market, y_rows = _build_rolling_dataset(returns, window=5)
        if len(X_market) < 30:
            return {"success": False, "ticker": ticker, "direction": "uncertain",
                    "probability_up": 0.5, "error": "insufficient_data"}

        # Append text features as constant columns (latest snapshot applied to all rows)
        text_vals = [float(v or 0) for v in [
            text_features.get("text_sentiment_mean", 0),
            text_features.get("text_polarity_skew", 0),
            text_features.get("text_recency_weighted_sentiment", 0),
        ]]

        X_aug = np.column_stack([
            np.array(X_market),
            np.tile(text_vals, (len(X_market), 1)),
        ])
        y = np.array(y_rows)

        from models.augmented import train_augmented_logistic
        from models.baselines import predict_logistic_regression, normalize_features

        X_train, X_test = X_aug[:-1], X_aug[-1:]
        y_train = y[:-1]
        X_train_n, X_test_n = normalize_features(X_train, X_test)

        weights = train_augmented_logistic(X_train_n, y_train)
        _, probs = predict_logistic_regression(X_test_n, weights)
        p_up = float(probs[0])

        return {
            "success": True,
            "ticker": ticker,
            "direction": "up" if p_up >= 0.5 else "down",
            "probability_up": round(p_up, 4),
            "model": "logistic_regression_augmented",
            "feature_set": "market+text",
            "n_training_samples": len(y_train),
        }
    except Exception as e:
        logger.error(f"run_augmented_forecast failed: {e}")
        return {"success": False, "ticker": ticker, "direction": "uncertain", "probability_up": 0.5, "error": str(e)}


def compare_forecasts(baseline: dict, augmented: dict | None) -> dict:
    """Tool: Compare baseline vs augmented forecasts.

    Returns delta, significance, and key drivers.
    """
    if augmented is None or not augmented.get("success"):
        return {
            "baseline_direction": baseline.get("direction", "uncertain"),
            "augmented_direction": None,
            "probability_delta": None,
            "delta_significant": False,
            "models_disagree": False,
            "key_drivers": ["market_technicals"],
            "recommendation": "use_baseline",
        }

    base_p = baseline.get("probability_up", 0.5)
    aug_p = augmented.get("probability_up", 0.5)
    delta = aug_p - base_p
    significant = abs(delta) > 0.03

    key_drivers = ["market_technicals"]
    if significant:
        if delta > 0:
            key_drivers.append("positive_text_sentiment")
        else:
            key_drivers.append("negative_text_sentiment")

    return {
        "baseline_direction": baseline.get("direction"),
        "augmented_direction": augmented.get("direction"),
        "baseline_probability": base_p,
        "augmented_probability": aug_p,
        "probability_delta": round(delta, 4),
        "delta_significant": significant,
        "models_disagree": baseline.get("direction") != augmented.get("direction"),
        "key_drivers": key_drivers,
        "recommendation": "use_augmented" if significant else "use_baseline",
    }


def _build_rolling_dataset(
    returns: np.ndarray,
    window: int = 5,
) -> tuple[list[list[float]], list[float]]:
    """Build rolling feature/target dataset from return series.

    Features: last `window` returns
    Target: next return direction (1=up, 0=down)
    """
    X = []
    y = []
    for i in range(window, len(returns) - 1):
        features = returns[i - window:i].tolist()
        target = 1.0 if returns[i] > 0 else 0.0
        X.append(features)
        y.append(target)
    return X, y
