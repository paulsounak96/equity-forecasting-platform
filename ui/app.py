"""Streamlit UI — Alternative Data Equity Forecasting Platform.

Section 23: The UI must show:
- Baseline forecast
- Augmented forecast (if available)
- Coverage indicators
- Explanation text
- Data ingestion report

Sources: Market (yfinance), Reddit, Yahoo Finance News, Finviz Fundamentals, SEC EDGAR, Finviz Charts.

The UI must never hang indefinitely.

Run with:
    streamlit run ui/app.py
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
sys.path.insert(0, str(Path(__file__).parent.parent))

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


# ── UI Layout ────────────────────────────────────────────────────────────────

st.title("📈 Alternative Data Equity Forecasting")
st.caption(
    "Enter a stock ticker. The system ingests market + alternative data signals, "
    "compares baseline vs augmented forecasts, and explains the difference honestly."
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
        st.write("📊 Ingesting market data…")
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

        st.write(f"✅ {market_ingestion.rows_fetched} days of market data "
                 f"({market_ingestion.coverage_start} → {market_ingestion.coverage_end})")

        # ── 2. Reddit Signals ─────────────────────────────────────────────
        st.write("💬 Ingesting Reddit signals…")
        tracker.start_stage()
        reddit_posts, reddit_ingestion = fetch_reddit_signals(ticker_input, resolved.company)
        tracker.end_stage("text_ingestion")

        if reddit_ingestion.success:
            st.write(f"✅ {reddit_ingestion.posts_fetched} Reddit posts ({reddit_ingestion.source})")
        else:
            st.write("⚠️ Reddit: no data (system continues)")

        # ── 3. Yahoo Finance News ────────────────────────────────────────
        st.write("📰 Ingesting Yahoo Finance News…")
        tracker.start_stage()
        news_articles, news_ingestion = fetch_news_signals(ticker_input)
        tracker.end_stage("news_ingestion")

        if news_ingestion.success:
            st.write(f"✅ {news_ingestion.articles_fetched} news articles ({news_ingestion.source})")
        else:
            st.write("⚠️ News: no data (system continues)")

        # ── 4. Finviz Fundamentals ───────────────────────────────────────
        st.write("📊 Ingesting Finviz fundamentals…")
        tracker.start_stage()
        fundamentals_snapshot, fundamentals_ingestion = fetch_fundamentals(ticker_input)
        tracker.end_stage("fundamentals_ingestion")

        if fundamentals_ingestion.success:
            st.write(f"✅ {fundamentals_ingestion.fields_fetched} fundamental fields ({fundamentals_ingestion.source})")
        else:
            st.write("⚠️ Fundamentals: no data (system continues)")

        # ── 5. SEC EDGAR Filings ─────────────────────────────────────────
        st.write("📜 Ingesting SEC EDGAR filings…")
        tracker.start_stage()
        filing_records, filings_ingestion = fetch_filings(ticker_input)
        tracker.end_stage("filings_ingestion")

        if filings_ingestion.success:
            st.write(f"✅ {filings_ingestion.filings_fetched} filings ({filings_ingestion.source})")
        else:
            st.write("⚠️ SEC filings: no data (system continues)")

        # ── 6. Finviz Chart Vision ───────────────────────────────────────
        st.write("🖼️ Ingesting chart images…")
        tracker.start_stage()
        vision_records, vision_ingestion = fetch_vision_signals(ticker_input)
        tracker.end_stage("vision_ingestion")

        if vision_ingestion.success:
            st.write(f"✅ {vision_ingestion.images_fetched} chart image(s) ({vision_ingestion.source})")
        else:
            st.write("⚠️ Vision: chart unavailable (system continues)")

        # ── 7. Feature Computation ───────────────────────────────────────
        st.write("⚙️ Computing features with metadata…")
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
        st.write("🤖 Training baseline (logistic + tree) vs augmented models…")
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
                    float(sd.get("social_mean_score") or 0) / 1000.0,  # scale
                    float(sd.get("social_mention_velocity_trend") or 0),
                ])
            else:
                alt_vals.extend([0.0, 0.0, 0.0])

            if fundamental_features and fundamental_features.metadata.support_count > 0:
                fd = fundamental_features.to_dict()
                alt_vals.extend([
                    float(fd.get("fund_target_upside_pct") or 0) / 100.0,  # scale
                    float(fd.get("fund_analyst_consensus") or 3.0) / 5.0,  # scale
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
        closes_for_forecast = [float(s.adj_close) for s in market_snapshots]
        value_forecast = compare_value_forecasts(
            ticker=ticker_input,
            closes=closes_for_forecast,
            effective_date=effective_date,
            alt_features={
                k: v for k, v in all_features.items()
                if k.startswith(("text_", "social_", "fund_", "vision_"))
            },
            horizon_days=1,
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

    # ── Data Ingestion Report ────────────────────────────────────────────
    st.subheader("📋 Data Ingestion Report")

    # Source status grid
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

    # Ingestion health details
    with st.expander("🔍 Ingestion Details", expanded=False):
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

    # ── Forecast Results ─────────────────────────────────────────────────
    st.divider()
    st.subheader("🎯 Forecast: Baseline vs Augmented")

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
            st.caption("Logistic regression + alt data (text, social, fundamentals)")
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

    # ── Evaluation Benchmark ─────────────────────────────────────────────
    if eval_result and not eval_result.degraded:
        st.divider()
        st.subheader("📈 Model Evaluation (Rolling Time Splits)")

        eval_data = pd.DataFrame([
            {"Model": "Historical Mean", "AUC": 0.5, "F1": "—", "Brier": eval_result.baseline_mean.brier_score},
            {"Model": "Baseline Logistic (Market)", "AUC": eval_result.baseline_logistic.auc,
             "F1": eval_result.baseline_logistic.f1, "Brier": eval_result.baseline_logistic.brier_score},
            {"Model": "Baseline Tree (Market)", "AUC": eval_result.baseline_tree.auc,
             "F1": eval_result.baseline_tree.f1, "Brier": eval_result.baseline_tree.brier_score},
            {"Model": "Augmented Logistic (+Text)", "AUC": eval_result.augmented_logistic.auc,
             "F1": eval_result.augmented_logistic.f1, "Brier": eval_result.augmented_logistic.brier_score},
            {"Model": "Augmented Tree (+Text)", "AUC": eval_result.augmented_tree.auc,
             "F1": eval_result.augmented_tree.f1, "Brier": eval_result.augmented_tree.brier_score},
        ])
        st.dataframe(eval_data, hide_index=True, use_container_width=True)

        d_col1, d_col2, d_col3 = st.columns(3)
        d_col1.metric("Δ AUC (Logistic)", f"{eval_result.delta_auc_logistic:+.4f}" if eval_result.delta_auc_logistic else "—")
        d_col2.metric("Δ AUC (Tree)", f"{eval_result.delta_auc_tree:+.4f}" if eval_result.delta_auc_tree else "—")
        d_col3.metric("Splits", eval_result.n_splits)

        st.caption(
            f"Stability: baseline AUC σ={eval_result.auc_std_baseline or 0:.4f}, "
            f"augmented AUC σ={eval_result.auc_std_augmented or 0:.4f}"
        )

    # ── Value Forecasting Benchmark ──────────────────────────────────────
    st.divider()
    st.subheader("💹 Stock Value Forecasting (Next-Day Price)")

    if value_forecast.models and not (len(value_forecast.models) == 1 and value_forecast.models[0].degraded):
        vf_rows = []
        for m in value_forecast.models:
            vf_rows.append({
                "Model": m.model_name,
                "Actual Last": f"${m.actual_last:.2f}" if m.actual_last is not None else "—",
                "Baseline Pred": f"${m.baseline_pred:.2f}" if m.baseline_pred is not None else "—",
                "Augmented Pred": f"${m.augmented_pred:.2f}" if m.augmented_pred is not None else "—",
                "Δ Pred": f"{m.delta_pred:+.2f}" if m.delta_pred is not None else "—",
                "Baseline MAE": m.baseline_metrics.mae,
                "Augmented MAE": m.augmented_metrics.mae,
                "Baseline RMSE": m.baseline_metrics.rmse,
                "Augmented RMSE": m.augmented_metrics.rmse,
            })
        st.dataframe(pd.DataFrame(vf_rows), hide_index=True, use_container_width=True)

        with st.expander("How to read this table", expanded=False):
            st.markdown(
                "- **Baseline Pred** uses market-only lag features.\n"
                "- **Augmented Pred** adds alternative features (text/vision/product) when available.\n"
                "- **Δ Pred** shows augmented minus baseline prediction for the next-day close.\n"
                "- **MAE/RMSE** are backtest errors on the recent time window (lower is better)."
            )
    else:
        reason = value_forecast.models[0].reason if value_forecast.models else "insufficient_data"
        st.info(f"Value forecasting unavailable: {reason}")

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
