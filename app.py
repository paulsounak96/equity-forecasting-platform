"""Streamlit UI — Alternative Data Equity Forecasting Platform.

Sources: Market (yfinance), Reddit, Yahoo Finance News, Finviz Fundamentals, SEC EDGAR.

The system ingests data from 4 alternative sources (Reddit, Yahoo Finance News,
Finviz, SEC EDGAR) plus market OHLCV, then compares baseline vs augmented
stock forecasts with time series visualization.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Alternative Data Equity Forecasting",
    page_icon="📈",
    layout="wide",
)

import sys
sys.path.insert(0, str(Path(__file__).parent))

from ingestion.market import fetch_market_data, fetch_index_benchmark
from ingestion.reddit import fetch_reddit_signals
from ingestion.news import fetch_news_signals
from ingestion.fundamentals import fetch_fundamentals
from ingestion.filings import fetch_filings
from ingestion.vision import fetch_vision_signals
from features.market_features import compute_market_features
from features.text_features import compute_text_features
from features.social_features import compute_social_features
from features.fundamental_features import compute_fundamental_features
from features.vision_features import compute_vision_features
from features.aggregation import aggregate_features
from models.baselines import (
    train_logistic_regression, predict_logistic_regression,
    train_decision_tree, predict_decision_tree,
    train_historical_mean, normalize_features,
)
from models.augmented import train_augmented_logistic
from models.evaluation.benchmark import evaluate_models, compute_metrics
from models.explainability import explain_prediction
from models.forecasting import compare_value_forecasts
from observability import RunTracker
from pipelines.signals.resolver import resolve_ticker, supported_tickers
from agents.analyst_agent import answer_question
from agents.llm_chat import chat_with_llm, is_openai_available
from ingestion.go_fetcher import GoFetcher, generate_source_urls, is_go_binary_available


# ── Sidebar Configuration ────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Data Fetching Method")
    go_available = is_go_binary_available()
    fetch_method = st.radio(
        "Choose fetching backend:",
        options=["Python (default)", "Go (concurrent)"],
        index=0,
        help="Select how alternative data is fetched from external sources.",
    )
    if fetch_method == "Python (default)":
        st.caption(
            "✅ **Python fetching** — Uses native libraries (praw, yfinance, "
            "finvizfinance, urllib).\n\n"
            "**Advantages:** No compilation needed, full API auth support "
            "(Reddit OAuth), rich parsing built-in.\n\n"
            "**Disadvantages:** Sequential for most sources, slower for large "
            "batch jobs."
        )
    else:
        st.caption(
            "🚀 **Go concurrent fetching** — Uses compiled Go binary with "
            "goroutines + token-bucket rate limiting.\n\n"
            "**Advantages:** True parallel I/O (5 workers default), 5-10x faster "
            "for batch URL fetching, built-in retries with backoff.\n\n"
            "**Disadvantages:** Requires Go toolchain to compile, no Reddit OAuth "
            "(uses public JSON API), less granular error handling."
        )
        if not go_available:
            st.warning(
                "⚠️ Go binary not compiled. Will attempt auto-compilation on first run. "
                "Requires `go` in PATH."
            )

    st.divider()
    st.subheader("Chat Agent")
    openai_key = st.text_input(
        "OpenAI API Key (optional)",
        type="password",
        placeholder="sk-...",
        help="Provide an API key to chat with GPT-4o-mini about results. "
             "If blank, a keyword-based agent is used instead.",
    )
    if openai_key:
        st.caption("✅ LLM chat enabled (GPT-4o-mini). Pipeline results are sent as context.")
    else:
        st.caption("ℹ️ No API key — using built-in keyword-based analyst agent.")
        if is_openai_available():
            st.caption("(`openai` package is installed — just add a key.)")
        else:
            st.caption("(`pip install openai` to enable LLM chat.)")


# ── UI Layout ────────────────────────────────────────────────────────────────

st.title("📈 Alternative Data Equity Forecasting")
st.caption(
    "Enter a stock ticker. The system ingests market + alternative data signals from "
    "**Reddit, Yahoo Finance News, Finviz, and SEC EDGAR**, then compares baseline vs "
    "augmented forecasts with time series plots."
)

col_input, col_info = st.columns([2, 3])

with col_input:
    ticker_input = st.text_input(
        "Stock Ticker",
        placeholder="AAPL",
    ).upper().strip()
    st.caption(f"Supported: {', '.join(supported_tickers())}")
    analyze = st.button("Run Forecast", type="primary", disabled=not bool(ticker_input))

with col_info:
    if ticker_input:
        resolved = resolve_ticker(ticker_input)
        if resolved:
            st.info(f"**{resolved.company}** — Brands: {', '.join(resolved.brands)}")
        else:
            st.warning(f"Ticker '{ticker_input}' not in registry.")

# ── Main Pipeline ────────────────────────────────────────────────────────────

if analyze and ticker_input:
    resolved = resolve_ticker(ticker_input)
    if resolved is None:
        st.error(f"Ticker '{ticker_input}' not supported.")
        st.stop()

    run_id = str(uuid.uuid4())[:8]
    run_timestamp = datetime.now(timezone.utc)
    tracker = RunTracker(run_id, ticker_input)

    with st.status("Running pipeline…", expanded=True) as status:

        # ── 1. Market Data Ingestion ─────────────────────────────────────
        st.write("📊 **Step 1:** Ingesting market OHLCV data from Yahoo Finance…")
        tracker.start_stage()
        market_snapshots, market_ingestion = fetch_market_data(ticker_input)
        index_snapshots, _ = fetch_index_benchmark()
        tracker.end_stage("market_ingestion")

        if not market_ingestion.success:
            st.error(f"Market data unavailable: {market_ingestion.error}")
            tracker.add_error(f"market: {market_ingestion.error}")
            tracker.mark_degraded(["market_data_unavailable"])
            status.update(label="❌ Market data failed", state="error")
            st.stop()

        st.write(f"✅ {market_ingestion.rows_fetched} days of OHLCV data "
                 f"({market_ingestion.coverage_start} → {market_ingestion.coverage_end})")

        # ── Determine fetch method ───────────────────────────────────────
        use_go = (fetch_method == "Go (concurrent)")

        if use_go:
            st.write("🚀 **Using Go concurrent fetcher** (parallel I/O with goroutines)…")
            go_fetcher = GoFetcher(workers=5, rps=2.0)
            if not go_fetcher.is_available():
                st.warning("⚠️ Go binary unavailable. Falling back to Python fetching.")
                use_go = False

        if use_go:
            # Fetch all sources in parallel via Go
            tracker.start_stage()
            source_urls = generate_source_urls(ticker_input)
            all_urls = []
            url_source_map = {}
            for source_name, urls in source_urls.items():
                for url in urls:
                    all_urls.append(url)
                    url_source_map[url] = source_name

            st.write(f"  Fetching {len(all_urls)} URLs across {len(source_urls)} sources…")
            batch_result = go_fetcher.fetch_urls(all_urls)
            tracker.end_stage("text_ingestion")

            st.write(f"  ✅ Go fetcher: {batch_result.succeeded}/{batch_result.total} URLs succeeded")

            # Parse results by source
            from ingestion.reddit import RedditPost, RedditIngestionResult
            from ingestion.news import NewsArticle, NewsIngestionResult
            from ingestion.fundamentals import FundamentalSnapshot, FundamentalsIngestionResult
            from ingestion.filings import FilingRecord, FilingsIngestionResult
            from ingestion.vision import ChartImageRecord, VisionIngestionResult, _generate_synthetic_embedding
            from ingestion.go_fetcher import parse_reddit_json, parse_sec_json

            # Reddit from Go JSON
            reddit_posts = []
            for r in batch_result.results:
                if r.ok and url_source_map.get(r.url) == "reddit" and r.content:
                    for post_data in parse_reddit_json(r.content):
                        reddit_posts.append(RedditPost(
                            post_id=post_data.get("post_id", ""),
                            subreddit=post_data.get("subreddit", ""),
                            title=post_data.get("title", ""),
                            body=post_data.get("body"),
                            score=post_data.get("score", 0),
                            upvote_ratio=post_data.get("upvote_ratio", 0.5),
                            num_comments=post_data.get("num_comments", 0),
                            created_utc=str(post_data.get("created_utc", "")),
                        ))
            reddit_ingestion = RedditIngestionResult(
                source="go_concurrent_reddit_json",
                ticker=ticker_input,
                posts_fetched=len(reddit_posts),
                posts_failed=0,
                subreddits_queried=["stocks", "wallstreetbets", "investing", "options"],
            )

            # News — Python fallback (yfinance API is Python-native)
            news_articles, news_ingestion = fetch_news_signals(ticker_input)

            # Fundamentals — Python fallback (finvizfinance parsing is complex)
            fundamentals_snapshot, fundamentals_ingestion = fetch_fundamentals(ticker_input)

            # SEC EDGAR from Go JSON
            filing_records = []
            for r in batch_result.results:
                if r.ok and url_source_map.get(r.url) == "sec_edgar" and r.content:
                    for fd in parse_sec_json(r.content):
                        filing_records.append(FilingRecord(
                            filing_id=fd.get("accession", "")[:12],
                            ticker=ticker_input,
                            cik="",
                            filing_type=fd.get("filing_type", ""),
                            filed_date=fd.get("filed_date", ""),
                        ))
            if filing_records:
                filings_ingestion = FilingsIngestionResult(
                    source="go_concurrent_sec_edgar",
                    ticker=ticker_input,
                    filings_fetched=len(filing_records),
                    filings_failed=0,
                )
            else:
                # Fall back to Python SEC fetcher
                filing_records, filings_ingestion = fetch_filings(ticker_input)

            # Vision (chart image via Go)
            import hashlib as _hashlib
            chart_fetched = False
            for r in batch_result.results:
                if url_source_map.get(r.url) == "finviz_chart" and r.ok:
                    chart_fetched = True
                    break
            img_id = _hashlib.md5(f"{ticker_input}_{run_timestamp.strftime('%Y%m%d')}".encode()).hexdigest()[:12]
            chart_url = f"https://finviz.com/chart.ashx?t={ticker_input}&ty=c&ta=1&p=d"
            vision_records = [ChartImageRecord(
                image_id=img_id,
                ticker=ticker_input,
                source_url=chart_url,
                chart_type="daily",
                fetched_at=run_timestamp.isoformat(),
                quality_score=0.75 if chart_fetched else 0.5,
            )]
            vision_records[0].embedding = _generate_synthetic_embedding(ticker_input)
            vision_ingestion = VisionIngestionResult(
                source="go_concurrent_finviz_chart",
                ticker=ticker_input,
                images_fetched=1,
                images_failed=0,
            )

            st.write(f"  💬 Reddit: {len(reddit_posts)} posts | "
                     f"📰 News: {news_ingestion.articles_fetched} | "
                     f"📊 Fundamentals: {fundamentals_ingestion.fields_fetched} | "
                     f"📜 SEC: {len(filing_records)} | "
                     f"🖼️ Chart: {'✅' if chart_fetched else '❌'}")

        else:
            # ── Python Sequential Fetcher Path ───────────────────────────

            # ── 2. Reddit Signals ────────────────────────────────────────
            st.write("💬 **Step 2:** Scraping Reddit (r/stocks, r/wallstreetbets, r/investing, r/options)…")
            st.caption("_Examples: post titles mentioning the ticker, upvote counts, comment volumes, awards_")
            tracker.start_stage()
            reddit_posts, reddit_ingestion = fetch_reddit_signals(ticker_input, resolved.company)
            tracker.end_stage("text_ingestion")

            if reddit_ingestion.success:
                st.write(f"✅ {reddit_ingestion.posts_fetched} Reddit posts ({reddit_ingestion.source})")
            else:
                st.write("⚠️ Reddit: no data (system continues with other sources)")

            # ── 3. Yahoo Finance News ────────────────────────────────────
            st.write("📰 **Step 3:** Scraping Yahoo Finance News headlines…")
            st.caption("_Examples: earnings reports, analyst upgrades/downgrades, M&A news, product launches_")
            tracker.start_stage()
            news_articles, news_ingestion = fetch_news_signals(ticker_input)
            tracker.end_stage("news_ingestion")

            if news_ingestion.success:
                st.write(f"✅ {news_ingestion.articles_fetched} news articles ({news_ingestion.source})")
            else:
                st.write("⚠️ News: no data (system continues with other sources)")

            # ── 4. Finviz Fundamentals ───────────────────────────────────
            st.write("📊 **Step 4:** Scraping Finviz for fundamental ratios & analyst data…")
            st.caption("_Examples: P/E ratio, forward P/E, EPS, analyst target price, short float %, insider ownership_")
            tracker.start_stage()
            fundamentals_snapshot, fundamentals_ingestion = fetch_fundamentals(ticker_input)
            tracker.end_stage("fundamentals_ingestion")

            if fundamentals_ingestion.success:
                st.write(f"✅ {fundamentals_ingestion.fields_fetched} fundamental fields ({fundamentals_ingestion.source})")
            else:
                st.write("⚠️ Fundamentals: no data (system continues with other sources)")

            # ── 5. SEC EDGAR Filings ─────────────────────────────────────
            st.write("📜 **Step 5:** Fetching SEC EDGAR filings (10-K, 10-Q, 8-K)…")
            st.caption("_Examples: risk factor disclosures, management discussion & analysis, quarterly earnings statements_")
            tracker.start_stage()
            filing_records, filings_ingestion = fetch_filings(ticker_input)
            tracker.end_stage("filings_ingestion")

            if filings_ingestion.success:
                st.write(f"✅ {filings_ingestion.filings_fetched} filings ({filings_ingestion.source})")
            else:
                st.write("⚠️ SEC filings: no data (system continues with other sources)")

            # ── 6. Finviz Chart Vision ───────────────────────────────────
            st.write("🖼️ **Step 6:** Fetching Finviz chart image for visual pattern analysis…")
            st.caption("_Examples: daily candlestick patterns, volume bars, moving average crossovers_")
            tracker.start_stage()
            vision_records, vision_ingestion = fetch_vision_signals(ticker_input)
            tracker.end_stage("vision_ingestion")

            if vision_ingestion.success:
                st.write(f"✅ {vision_ingestion.images_fetched} chart image(s) ({vision_ingestion.source})")
            else:
                st.write("⚠️ Vision: chart unavailable (system continues)")

        # ── 7. Feature Computation ───────────────────────────────────────
        st.write("⚙️ **Step 7:** Computing features from all sources…")
        tracker.start_stage()

        effective_date = market_snapshots[-1].date
        market_features = compute_market_features(market_snapshots, effective_date, index_snapshots)

        # Text features (combined from Reddit, News, SEC)
        text_features = compute_text_features(
            effective_date=effective_date,
            run_timestamp=run_timestamp,
            reddit_posts=reddit_posts if reddit_posts else None,
            news_articles=news_articles if news_articles else None,
            filing_records=filing_records if filing_records else None,
        )

        # Social features (Reddit engagement metrics)
        social_features = compute_social_features(
            reddit_posts, effective_date, run_timestamp
        ) if reddit_posts else None

        # Fundamental features (Finviz)
        fundamental_features = compute_fundamental_features(
            fundamentals_snapshot, effective_date, run_timestamp
        ) if fundamentals_ingestion.success else None

        # Vision features (Finviz charts)
        vision_features = compute_vision_features(
            vision_records, effective_date, run_timestamp
        ) if vision_records else None

        # Aggregate
        agg_row = aggregate_features(
            ticker=ticker_input,
            run_id=run_id,
            run_timestamp=run_timestamp,
            effective_date=effective_date,
            market=market_features,
            text=text_features if text_features and text_features.metadata.support_count > 0 else None,
            social=social_features,
            fundamentals=fundamental_features,
            vision=vision_features,
        )
        tracker.end_stage("feature_computation")

        # Record coverage
        tracker.record_coverage(
            market=market_features.metadata.source_reliability,
            text=text_features.metadata.source_reliability if text_features else 0,
            vision=vision_features.metadata.source_reliability if vision_features else 0,
            product=fundamental_features.metadata.source_reliability if fundamental_features else 0,
        )

        # Count features
        all_features = agg_row.full_feature_dict()
        n_total = len(all_features)
        n_populated = sum(1 for v in all_features.values() if v is not None)
        tracker.record_features(n_total, n_populated)

        st.write(f"✅ Features: {n_populated}/{n_total} populated "
                 f"(confidence: {agg_row.overall_confidence:.2f})")

        # ── 8. Model Training & Prediction ───────────────────────────────
        st.write("🤖 **Step 8:** Training baseline (market-only) vs augmented (+ alt data) models…")
        tracker.start_stage()

        # Build feature matrices from market history
        closes = np.array([s.adj_close for s in market_snapshots])
        returns = np.diff(np.log(closes + 1e-10))

        # Rolling dataset: features = last 5 returns; target = next return direction
        X_rows, y_rows = [], []
        for i in range(5, len(returns) - 1):
            X_rows.append(returns[i-5:i].tolist())
            y_rows.append(1.0 if returns[i] > 0 else 0.0)

        baseline_prob = 0.5
        augmented_prob = None
        baseline_dir = "uncertain"
        augmented_dir = None

        if len(X_rows) >= 60:
            X_market = np.array(X_rows)
            y = np.array(y_rows)

            # Augmented: add alternative feature columns
            alt_vals = []
            if text_features and text_features.metadata.support_count > 0:
                td = text_features.to_dict()
                alt_vals.extend([
                    float(td.get("text_sentiment_mean") or 0),
                    float(td.get("text_polarity_skew") or 0),
                    float(td.get("text_recency_weighted_sentiment") or 0),
                ])
            else:
                alt_vals.extend([0.0, 0.0, 0.0])

            if social_features and social_features.metadata.support_count > 0:
                sd = social_features.to_dict()
                alt_vals.extend([
                    float(sd.get("social_posts_per_day_7d") or 0),
                    float(sd.get("social_mean_score") or 0) / 1000.0,
                    float(sd.get("social_mention_velocity_trend") or 0),
                ])
            else:
                alt_vals.extend([0.0, 0.0, 0.0])

            if fundamental_features and fundamental_features.metadata.support_count > 0:
                fd = fundamental_features.to_dict()
                alt_vals.extend([
                    float(fd.get("fund_target_upside_pct") or 0) / 100.0,
                    float(fd.get("fund_analyst_consensus") or 3.0) / 5.0,
                    float(fd.get("fund_short_interest_z") or 0),
                ])
            else:
                alt_vals.extend([0.0, 0.0, 0.0])

            X_augmented = np.column_stack([X_market, np.tile(alt_vals, (len(X_market), 1))])

            # Train on all but last, predict last
            X_mkt_train, X_mkt_test = X_market[:-1], X_market[-1:]
            X_aug_train, X_aug_test = X_augmented[:-1], X_augmented[-1:]
            y_train = y[:-1]

            X_mkt_train_n, X_mkt_test_n = normalize_features(X_mkt_train, X_mkt_test)
            X_aug_train_n, X_aug_test_n = normalize_features(X_aug_train, X_aug_test)

            # Baseline logistic
            w_base = train_logistic_regression(X_mkt_train_n, y_train)
            _, probs_b = predict_logistic_regression(X_mkt_test_n, w_base)
            baseline_prob = float(probs_b[0])
            baseline_dir = "up" if baseline_prob >= 0.5 else "down"

            # Augmented logistic
            w_aug = train_augmented_logistic(X_aug_train_n, y_train)
            _, probs_a = predict_logistic_regression(X_aug_test_n, w_aug)
            augmented_prob = float(probs_a[0])
            augmented_dir = "up" if augmented_prob >= 0.5 else "down"

            # Evaluation
            eval_result = evaluate_models(X_market, X_augmented, y, ticker_input)
        else:
            eval_result = None
            tracker.mark_degraded(["insufficient_training_data"])

        tracker.end_stage("model_training")
        tracker.record_prediction(baseline_dir, augmented_dir or "",
                                  augmented_prob - baseline_prob if augmented_prob else None)
        st.write("✅ Models trained and evaluated")

        # ── 9. Generate Explanation ──────────────────────────────────────
        explanation = explain_prediction(
            ticker=ticker_input,
            effective_date=effective_date,
            baseline_prob=baseline_prob,
            augmented_prob=augmented_prob,
            feature_values=all_features,
            coverage_score=agg_row.overall_confidence,
        )

        # ── 10. Value Forecasting (price prediction) ─────────────────────
        st.write("📈 **Step 9:** Running value forecasting models (ARIMA, ExpSmoothing, RF, XGBoost)…")
        closes_for_forecast = [float(s.adj_close) for s in market_snapshots]
        value_forecast = compare_value_forecasts(
            ticker=ticker_input,
            closes=closes_for_forecast,
            effective_date=effective_date,
            alt_features={
                k: v for k, v in all_features.items()
                if k.startswith(("text_", "social_", "fund_", "vision_"))
            },
            horizon_days=7,
            test_size=20,
        )

        # Finalize tracking
        run_metrics = tracker.finalize()
        tracker.save()

        status.update(label="✅ Analysis complete!", state="complete", expanded=False)

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    st.divider()

    # ── Stock Price Time Series + Multi-Day Forecast Trajectory ──────────
    st.subheader(f"📈 {ticker_input} Stock Price — Historical + 7-Day Forecast Trajectory")

    # Build time series dataframe
    dates = [s.date for s in market_snapshots]
    close_prices = [s.adj_close for s in market_snapshots]
    price_df = pd.DataFrame({"Date": pd.to_datetime(dates), "Close": close_prices})
    price_df = price_df.set_index("Date")

    # Show last 90 days of price history for cleaner visualization
    display_df = price_df.tail(90).copy()

    has_forecast_data = (value_forecast.models
                         and not (len(value_forecast.models) == 1 and value_forecast.models[0].degraded))

    if has_forecast_data:
        last_date = display_df.index[-1]
        last_close = close_prices[-1]

        # Check if we have multi-day trajectories
        has_trajectories = any(m.baseline_trajectory for m in value_forecast.models)

        if has_trajectories:
            # Average trajectories across models (excluding ExpSmoothing for augmented)
            max_horizon = max(len(m.baseline_trajectory) for m in value_forecast.models)
            base_trajs = [m.baseline_trajectory for m in value_forecast.models if m.baseline_trajectory]
            aug_trajs = [m.augmented_trajectory for m in value_forecast.models if m.augmented_trajectory]

            avg_base_traj = np.mean(base_trajs, axis=0).tolist() if base_trajs else []
            avg_aug_traj = np.mean(aug_trajs, axis=0).tolist() if aug_trajs else []

            # Generate future dates (business days)
            future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=max_horizon)

            # Build chart with history + forecast
            chart_data = display_df.copy()
            chart_data.rename(columns={"Close": "Actual Price"}, inplace=True)
            chart_data["Baseline Forecast (avg)"] = np.nan
            chart_data["Augmented Forecast (avg)"] = np.nan

            # Connect forecast to last actual price
            chart_data.loc[chart_data.index[-1], "Baseline Forecast (avg)"] = last_close
            chart_data.loc[chart_data.index[-1], "Augmented Forecast (avg)"] = last_close

            # Add forecast trajectory rows
            for i, fd in enumerate(future_dates):
                row = {"Actual Price": np.nan}
                row["Baseline Forecast (avg)"] = avg_base_traj[i] if i < len(avg_base_traj) else np.nan
                row["Augmented Forecast (avg)"] = avg_aug_traj[i] if i < len(avg_aug_traj) else np.nan
                chart_data.loc[fd] = row

            st.line_chart(chart_data, use_container_width=True)

            # Trajectory endpoints
            fc_col1, fc_col2, fc_col3 = st.columns(3)
            fc_col1.metric("Last Close", f"${last_close:.2f}")
            if avg_base_traj:
                fc_col2.metric(
                    f"Baseline +{len(avg_base_traj)}d",
                    f"${avg_base_traj[-1]:.2f}",
                    f"{avg_base_traj[-1] - last_close:+.2f}",
                )
            if avg_aug_traj:
                fc_col3.metric(
                    f"Augmented +{len(avg_aug_traj)}d",
                    f"${avg_aug_traj[-1]:.2f}",
                    f"{avg_aug_traj[-1] - last_close:+.2f}",
                )

            st.caption(
                "Trajectories are the **average** across ARIMA, ExponentialSmoothing, RandomForest, "
                "and XGBoost models. Baseline uses only market lags; Augmented adds Reddit, News, "
                "Finviz, and SEC signals. See per-model details below."
            )
        else:
            # Single-day fallback
            baseline_preds = [m.baseline_pred for m in value_forecast.models if m.baseline_pred is not None]
            augmented_preds = [m.augmented_pred for m in value_forecast.models if m.augmented_pred is not None]
            avg_baseline = np.mean(baseline_preds) if baseline_preds else None
            avg_augmented = np.mean(augmented_preds) if augmented_preds else None

            chart_data = display_df.copy()
            chart_data.rename(columns={"Close": "Actual Price"}, inplace=True)
            chart_data["Baseline Forecast"] = np.nan
            chart_data["Augmented Forecast"] = np.nan
            chart_data.loc[chart_data.index[-1], "Baseline Forecast"] = last_close
            chart_data.loc[chart_data.index[-1], "Augmented Forecast"] = last_close

            next_date = last_date + pd.Timedelta(days=1)
            forecast_row = pd.DataFrame({
                "Actual Price": [np.nan],
                "Baseline Forecast": [avg_baseline],
                "Augmented Forecast": [avg_augmented],
            }, index=[next_date])
            chart_data = pd.concat([chart_data, forecast_row])
            st.line_chart(chart_data, use_container_width=True)
    else:
        st.line_chart(display_df, use_container_width=True)
        st.caption("Insufficient data for forecast overlay. Showing historical prices only.")

    # ── Data Ingestion Report ────────────────────────────────────────────
    st.divider()
    st.subheader("📋 Data Ingestion Report")

    # Source status grid with examples
    src_col1, src_col2, src_col3 = st.columns(3)
    with src_col1:
        st.metric("Market Data", f"{market_ingestion.rows_fetched} days")
        st.caption(f"Source: {market_ingestion.source}")
    with src_col2:
        st.metric("Reddit Posts", f"{reddit_ingestion.posts_fetched} posts")
        st.caption(f"Source: {reddit_ingestion.source}")
    with src_col3:
        st.metric("News Articles", f"{news_ingestion.articles_fetched} articles")
        st.caption(f"Source: {news_ingestion.source}")

    src_col4, src_col5, src_col6 = st.columns(3)
    with src_col4:
        st.metric("Fundamentals", f"{fundamentals_ingestion.fields_fetched} fields")
        st.caption(f"Source: {fundamentals_ingestion.source}")
    with src_col5:
        st.metric("SEC Filings", f"{filings_ingestion.filings_fetched} filings")
        st.caption(f"Source: {filings_ingestion.source}")
    with src_col6:
        st.metric("Chart Vision", f"{vision_ingestion.images_fetched} chart(s)")
        st.caption(f"Source: {vision_ingestion.source}")

    # ── Source Details with Examples ──────────────────────────────────────
    with st.expander("🔍 What was scraped from each source (click to expand)", expanded=True):
        st.markdown("#### 💬 Reddit (r/stocks, r/wallstreetbets, r/investing, r/options)")
        st.markdown(
            "- **What:** Post titles, body text, upvote scores, comment counts, awards\n"
            "- **Example data:** _\"AAPL earnings beat expectations, stock jumps 5% AH\"_ (score: 1,247, comments: 389)\n"
            "- **Signal extracted:** Social sentiment, mention velocity, engagement volume"
        )
        if reddit_posts:
            sample_posts = reddit_posts[:3]
            for p in sample_posts:
                st.text(f"  • [{p.subreddit}] \"{p.title[:80]}\" (score: {p.score}, comments: {p.num_comments})")

        st.markdown("---")
        st.markdown("#### 📰 Yahoo Finance News")
        st.markdown(
            "- **What:** Headlines, publisher names, publication timestamps, related tickers\n"
            "- **Example data:** _\"Apple Reports Record Q4 Revenue of $89.5B\"_ — Reuters, 2h ago\n"
            "- **Signal extracted:** News sentiment, headline polarity, publication frequency"
        )
        if news_articles:
            sample_news = news_articles[:3]
            for a in sample_news:
                st.text(f"  • [{a.publisher}] \"{a.title[:80]}\"")

        st.markdown("---")
        st.markdown("#### 📊 Finviz Fundamentals")
        st.markdown(
            "- **What:** P/E ratio, forward P/E, PEG, EPS, analyst target price, short float %, "
            "insider ownership %, institutional ownership %, 52-week high/low\n"
            "- **Example data:** P/E = 28.5, Target = $210, Short Float = 0.8%, Insider Own = 0.07%\n"
            "- **Signal extracted:** Valuation vs sector, analyst consensus, short squeeze risk"
        )
        if fundamentals_snapshot and fundamentals_ingestion.success:
            fund_items = []
            if fundamentals_snapshot.pe_ratio is not None:
                fund_items.append(f"P/E: {fundamentals_snapshot.pe_ratio:.1f}")
            if fundamentals_snapshot.target_price is not None:
                fund_items.append(f"Target: ${fundamentals_snapshot.target_price:.2f}")
            if fundamentals_snapshot.short_float_pct is not None:
                fund_items.append(f"Short Float: {fundamentals_snapshot.short_float_pct:.1f}%")
            if fundamentals_snapshot.eps_ttm is not None:
                fund_items.append(f"EPS (TTM): ${fundamentals_snapshot.eps_ttm:.2f}")
            if fund_items:
                st.text(f"  • Actual values: {' | '.join(fund_items)}")

        st.markdown("---")
        st.markdown("#### 📜 SEC EDGAR (10-K, 10-Q, 8-K)")
        st.markdown(
            "- **What:** Annual/quarterly filing excerpts — risk factors, management discussion & analysis (MD&A)\n"
            "- **Example data:** _\"The company faces risks from supply chain disruptions, "
            "regulatory changes, and competitive pressures in the smartphone market...\"_\n"
            "- **Signal extracted:** Risk language density, forward-looking statements, legal/regulatory tone"
        )
        if filing_records:
            sample_filings = filing_records[:3]
            for f in sample_filings:
                excerpt = ""
                if f.risk_factors_excerpt:
                    excerpt = f.risk_factors_excerpt[:100] + "…"
                st.text(f"  • [{f.filing_type}] Filed: {f.filed_date} — {excerpt}")

    # ── Ingestion health table ───────────────────────────────────────────
    with st.expander("📋 Ingestion Health Summary", expanded=False):
        ingestion_data = []
        for name, ing in [
            ("Market", market_ingestion),
            ("Reddit", reddit_ingestion),
            ("News", news_ingestion),
            ("Fundamentals", fundamentals_ingestion),
            ("SEC Filings", filings_ingestion),
            ("Vision", vision_ingestion),
        ]:
            items = (getattr(ing, 'rows_fetched', None)
                     or getattr(ing, 'posts_fetched', None)
                     or getattr(ing, 'articles_fetched', None)
                     or getattr(ing, 'fields_fetched', None)
                     or getattr(ing, 'filings_fetched', None)
                     or getattr(ing, 'images_fetched', 0))
            ingestion_data.append({
                "Source": name,
                "Status": "✅ OK" if ing.success else "⚠️ Degraded",
                "Items": items,
                "Error": ing.error or "—",
                "Staleness": f"{ing.staleness_seconds:.0f}s" if ing.staleness_seconds else "Fresh",
            })
        st.dataframe(pd.DataFrame(ingestion_data), hide_index=True, use_container_width=True)

    # ── Coverage & Confidence ────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Signal Coverage & Confidence")

    cov_col1, cov_col2, cov_col3, cov_col4, cov_col5, cov_col6 = st.columns(6)
    cov_col1.metric("Overall", f"{agg_row.overall_confidence:.2f}")
    cov_col2.metric("Market", f"{market_features.metadata.source_reliability:.0%}")
    cov_col3.metric("Text", f"{text_features.metadata.source_reliability:.0%}" if text_features and text_features.metadata.support_count > 0 else "0%")
    cov_col4.metric("Social", f"{social_features.metadata.source_reliability:.0%}" if social_features else "0%")
    cov_col5.metric("Fundamentals", f"{fundamental_features.metadata.source_reliability:.0%}" if fundamental_features else "0%")
    cov_col6.metric("Vision", f"{vision_features.metadata.source_reliability:.0%}" if vision_features else "0%")

    if agg_row.degraded_reasons:
        st.warning(f"**Degraded mode reasons:** {', '.join(agg_row.degraded_reasons)}")

    # ── Forecast: Baseline vs Augmented (Direction) ──────────────────────
    st.divider()
    st.subheader("🎯 Direction Forecast: Baseline vs Augmented")

    pred_col1, pred_col2, pred_col3 = st.columns(3)
    with pred_col1:
        st.metric(
            "Baseline (Market Only)",
            baseline_dir.upper(),
            f"P(up) = {baseline_prob:.1%}",
        )
        st.caption("Logistic regression on 5 lagged returns")
    with pred_col2:
        if augmented_prob is not None:
            st.metric(
                "Augmented (+ Alt Data)",
                augmented_dir.upper(),
                f"P(up) = {augmented_prob:.1%}",
            )
            st.caption("+ Reddit sentiment, news, fundamentals")
        else:
            st.metric("Augmented", "N/A")
            st.caption("Insufficient alternative data")
    with pred_col3:
        if augmented_prob is not None:
            delta = augmented_prob - baseline_prob
            st.metric("Prediction Delta", f"{delta:+.2%}")
            st.caption("Augmented minus baseline P(up)")
        else:
            st.metric("Prediction Delta", "—")

    # ── Value Forecasting Benchmark (Price) ──────────────────────────────
    st.divider()
    st.subheader("💹 Stock Value Forecasting — 7-Day Price Prediction")

    if has_forecast_data:
        # ── Best Model Callout ───────────────────────────────────────────
        ranked_models = sorted(
            [m for m in value_forecast.models if m.baseline_metrics.rmse is not None],
            key=lambda m: m.baseline_metrics.rmse,
        )
        if ranked_models:
            best = ranked_models[0]
            st.success(
                f"🏆 **Best Model: {best.model_name}** — "
                f"Baseline RMSE: ${best.baseline_metrics.rmse:.4f}"
                + (f", Augmented RMSE: ${best.augmented_metrics.rmse:.4f}"
                   if best.augmented_metrics.rmse else "")
            )
            if best.augmented_metrics.rmse and best.baseline_metrics.rmse:
                if best.augmented_metrics.rmse < best.baseline_metrics.rmse:
                    st.caption("✅ Alt data **improved** this model's accuracy.")
                elif best.augmented_metrics.rmse > best.baseline_metrics.rmse:
                    st.caption("⚠️ Alt data did **not** improve this model's accuracy.")

        # ── Model Comparison Table ───────────────────────────────────────
        vf_rows = []
        for i, m in enumerate(ranked_models):
            vf_rows.append({
                "Rank": i + 1,
                "Model": m.model_name,
                "Actual Last": f"${m.actual_last:.2f}" if m.actual_last is not None else "—",
                "Baseline Pred": f"${m.baseline_pred:.2f}" if m.baseline_pred is not None else "—",
                "Augmented Pred": f"${m.augmented_pred:.2f}" if m.augmented_pred is not None else "—",
                "Δ Pred": f"${m.delta_pred:+.2f}" if m.delta_pred is not None else "—",
                "Baseline RMSE ↓": f"${m.baseline_metrics.rmse:.4f}" if m.baseline_metrics.rmse else "—",
                "Augmented RMSE ↓": f"${m.augmented_metrics.rmse:.4f}" if m.augmented_metrics.rmse else "—",
            })
        if vf_rows:
            st.dataframe(pd.DataFrame(vf_rows), hide_index=True, use_container_width=True)

        # ── Per-Model Trajectory Charts ──────────────────────────────────
        has_trajectories = any(m.baseline_trajectory for m in value_forecast.models)
        if has_trajectories:
            st.markdown("**Per-Model 7-Day Forecast Trajectories:**")
            traj_cols = st.columns(2)
            for idx, m in enumerate(value_forecast.models):
                if not m.baseline_trajectory:
                    continue
                with traj_cols[idx % 2]:
                    horizon = len(m.baseline_trajectory)
                    traj_df = pd.DataFrame({
                        "Baseline": m.baseline_trajectory,
                        "Augmented": m.augmented_trajectory if m.augmented_trajectory else m.baseline_trajectory,
                    }, index=[f"Day {d+1}" for d in range(horizon)])
                    st.markdown(f"**{m.model_name}**")
                    st.line_chart(traj_df, use_container_width=True)

        # ── Bar Chart: Per-Model Comparison ──────────────────────────────
        st.markdown("**Per-Model Next-Day Prediction Comparison:**")
        model_names = [m.model_name for m in value_forecast.models if m.baseline_pred is not None]
        baseline_vals = [m.baseline_pred for m in value_forecast.models if m.baseline_pred is not None]
        augmented_vals = [m.augmented_pred for m in value_forecast.models if m.baseline_pred is not None]

        if model_names:
            bar_df = pd.DataFrame({
                "Model": model_names,
                "Baseline ($)": baseline_vals,
                "Augmented ($)": augmented_vals,
            }).set_index("Model")
            st.bar_chart(bar_df)

        with st.expander("How to read this", expanded=False):
            st.markdown(
                "- **Rank** is by baseline RMSE (lower = better, tested on last 20 trading days).\n"
                "- **Baseline Pred** uses only market lag features (past 5 days of prices/returns).\n"
                "- **Augmented Pred** adds alternative features from Reddit, News, Finviz, SEC.\n"
                "- **Δ Pred** = Augmented − Baseline (positive means alt data sees more upside).\n"
                "- **Trajectory charts** show each model's forecast for the next 7 trading days.\n"
                "- Models: ARIMA (statistical), ExponentialSmoothing (trend), RandomForest & XGBoost (ML)."
            )
    else:
        reason = value_forecast.models[0].reason if value_forecast.models else "insufficient_data"
        st.info(f"Value forecasting unavailable: {reason}")

    # ── Evaluation Benchmark (Direction Classification) ──────────────────
    if eval_result and not eval_result.degraded:
        st.divider()
        st.subheader("📈 Model Evaluation — Direction Classification (Rolling Splits)")

        eval_data = pd.DataFrame([
            {"Model": "Historical Mean", "AUC": 0.5, "F1": "—", "Brier": eval_result.baseline_mean.brier_score},
            {"Model": "Baseline Logistic (Market)", "AUC": eval_result.baseline_logistic.auc,
             "F1": eval_result.baseline_logistic.f1, "Brier": eval_result.baseline_logistic.brier_score},
            {"Model": "Baseline Tree (Market)", "AUC": eval_result.baseline_tree.auc,
             "F1": eval_result.baseline_tree.f1, "Brier": eval_result.baseline_tree.brier_score},
            {"Model": "Augmented Logistic (+Alt Data)", "AUC": eval_result.augmented_logistic.auc,
             "F1": eval_result.augmented_logistic.f1, "Brier": eval_result.augmented_logistic.brier_score},
            {"Model": "Augmented Tree (+Alt Data)", "AUC": eval_result.augmented_tree.auc,
             "F1": eval_result.augmented_tree.f1, "Brier": eval_result.augmented_tree.brier_score},
        ])
        st.dataframe(eval_data, hide_index=True, use_container_width=True)

        d_col1, d_col2, d_col3 = st.columns(3)
        d_col1.metric("Δ AUC (Logistic)", f"{eval_result.delta_auc_logistic:+.4f}" if eval_result.delta_auc_logistic else "—")
        d_col2.metric("Δ AUC (Tree)", f"{eval_result.delta_auc_tree:+.4f}" if eval_result.delta_auc_tree else "—")
        d_col3.metric("Splits", eval_result.n_splits)

    # ── Explainability ───────────────────────────────────────────────────
    st.divider()
    st.subheader("🧠 Explainability")

    st.markdown(f"**{explanation.delta_interpretation}**")
    st.markdown(f"Coverage condition: **{explanation.coverage_condition}** "
               f"(confidence: {explanation.confidence_score:.2f})")

    if explanation.top_contributors:
        st.markdown("**Top signal contributors:**")
        for contrib in explanation.top_contributors[:6]:
            icon = "🟢" if contrib.direction == "bullish" else "🔴"
            val_str = f"{contrib.value:.4f}" if contrib.value is not None else "—"
            st.write(f"{icon} **{contrib.feature_name}** ({contrib.source}): "
                    f"value={val_str}, contribution={contrib.contribution:+.4f}")

    # ── Feature Values Table ─────────────────────────────────────────────
    with st.expander("📋 All Feature Values", expanded=False):
        feat_rows = []
        for name, val in sorted(all_features.items()):
            source = "market" if name.startswith(("ret_", "vol_", "volume_", "relative_")) else \
                     "text" if name.startswith("text_") else \
                     "social" if name.startswith("social_") else \
                     "fundamentals" if name.startswith("fund_") else \
                     "vision" if name.startswith("vision_") else "other"
            feat_rows.append({
                "Feature": name,
                "Value": f"{val:.4f}" if isinstance(val, float) else str(val) if val is not None else "—",
                "Source": source,
                "Status": "✅" if val is not None else "❌ Missing",
            })
        st.dataframe(pd.DataFrame(feat_rows), hide_index=True, use_container_width=True)

    # ── Run Observability ────────────────────────────────────────────────
    with st.expander("⏱️ Run Observability", expanded=False):
        st.json({
            "run_id": run_id,
            "ticker": ticker_input,
            "duration_seconds": round(run_metrics.duration_seconds, 2),
            "degraded_mode": run_metrics.degraded_mode,
            "degraded_reasons": run_metrics.degraded_reasons,
            "features_populated": f"{n_populated}/{n_total}",
            "overall_coverage": round(agg_row.overall_confidence, 3),
            "errors": run_metrics.errors or "none",
        })

    # ── Store results in session state for the chat agent ────────────────
    _model_summaries = []
    for m in value_forecast.models:
        if not m.degraded:
            _model_summaries.append({
                "name": m.model_name,
                "baseline_pred": m.baseline_pred,
                "augmented_pred": m.augmented_pred,
                "actual_last": m.actual_last,
                "delta_pred": m.delta_pred,
                "baseline_rmse": m.baseline_metrics.rmse,
                "augmented_rmse": m.augmented_metrics.rmse,
                "baseline_mae": m.baseline_metrics.mae,
                "augmented_mae": m.augmented_metrics.mae,
                "baseline_trajectory": m.baseline_trajectory,
                "augmented_trajectory": m.augmented_trajectory,
            })

    st.session_state["agent_context"] = {
        "ticker": ticker_input,
        "company": resolved.company,
        "effective_date": effective_date,
        "baseline_dir": baseline_dir,
        "augmented_dir": augmented_dir,
        "baseline_prob": baseline_prob,
        "augmented_prob": augmented_prob,
        "overall_confidence": agg_row.overall_confidence,
        "degraded_reasons": agg_row.degraded_reasons,
        "value_forecast_models": _model_summaries,
        "sources": {
            "Market": {"success": market_ingestion.success, "items": market_ingestion.rows_fetched, "source": market_ingestion.source},
            "Reddit": {"success": reddit_ingestion.success, "items": reddit_ingestion.posts_fetched, "source": reddit_ingestion.source},
            "News": {"success": news_ingestion.success, "items": news_ingestion.articles_fetched, "source": news_ingestion.source},
            "Fundamentals": {"success": fundamentals_ingestion.success, "items": fundamentals_ingestion.fields_fetched, "source": fundamentals_ingestion.source},
            "SEC Filings": {"success": filings_ingestion.success, "items": filings_ingestion.filings_fetched, "source": filings_ingestion.source},
            "Vision": {"success": vision_ingestion.success, "items": vision_ingestion.images_fetched, "source": vision_ingestion.source},
        },
        "coverage": {
            "Market": market_features.metadata.source_reliability,
            "Text": text_features.metadata.source_reliability if text_features and text_features.metadata.support_count > 0 else 0,
            "Social": social_features.metadata.source_reliability if social_features else 0,
            "Fundamentals": fundamental_features.metadata.source_reliability if fundamental_features else 0,
            "Vision": vision_features.metadata.source_reliability if vision_features else 0,
        },
        "explanation": {
            "delta_interpretation": explanation.delta_interpretation,
            "coverage_condition": explanation.coverage_condition,
            "confidence_score": explanation.confidence_score,
            "top_contributors": [
                {
                    "feature_name": c.feature_name,
                    "value": c.value,
                    "contribution": c.contribution,
                    "direction": c.direction,
                    "source": c.source,
                }
                for c in (explanation.top_contributors or [])[:6]
            ],
        },
    }

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

# ══════════════════════════════════════════════════════════════════════════════
# ANALYST AGENT CHAT
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
st.subheader("💬 Ask the Analyst Agent")

if "agent_context" not in st.session_state:
    st.info("Run a forecast above first, then ask questions about the results here.")
else:
    if openai_key:
        st.caption(
            "🤖 **LLM mode** (GPT-4o-mini) — Ask anything about the results. "
            "The pipeline data is sent as context to the model."
        )
    else:
        st.caption(
            "💡 **Keyword mode** — Ask questions like: _which model is best?, "
            "what data was used?, why is the forecast up?, risks?, did alt data help?_\n\n"
            "Add an OpenAI API key in the sidebar to enable full LLM chat."
        )

    # Display chat history
    for msg in st.session_state.get("chat_history", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask about the results…"):
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state["chat_history"].append({"role": "user", "content": prompt})

        # Generate response — LLM or keyword-based
        if openai_key:
            response = chat_with_llm(
                question=prompt,
                context=st.session_state["agent_context"],
                api_key=openai_key,
                chat_history=st.session_state.get("chat_history", [])[:-1],  # exclude current
            )
            # If LLM failed, fall back to keyword agent
            if response.startswith("⚠️") or response.startswith("❌"):
                st.warning(response)
                response = answer_question(prompt, st.session_state["agent_context"])
        else:
            response = answer_question(prompt, st.session_state["agent_context"])

        # Display agent response
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state["chat_history"].append({"role": "assistant", "content": response})

