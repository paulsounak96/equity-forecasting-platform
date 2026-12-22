"""Streamlit entry point for the current equity research snapshot."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from pipelines.research_snapshot import ResearchSnapshot, build_research_snapshot
from pipelines.signals.resolver import supported_tickers


st.set_page_config(page_title="Equity research", page_icon="📈", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def load_snapshot(ticker: str) -> ResearchSnapshot:
    return build_research_snapshot(ticker)


def show_sources(snapshot: ResearchSnapshot) -> None:
    st.subheader("Alternative data observed now")
    st.caption(
        "These are current descriptive snapshots. They are not inputs to the forecasts above. "
        "A missing source stays missing."
    )
    available = sum(source.status == "available" for source in snapshot.sources)
    st.metric("Sources with observations", f"{available} / {len(snapshot.sources)}")

    for left, right in (snapshot.sources[:2], snapshot.sources[2:]):
        cols = st.columns(2)
        for col, source in zip(cols, (left, right)):
            with col, st.container(border=True):
                st.markdown(f"**{source.name}** · {source.status}")
                st.metric(source.unit.capitalize(), source.count if source.status == "available" else "—")
                st.caption(f"Source: {source.source or 'unavailable'}")
                st.caption(f"Latest observation: {source.latest_observation or 'unknown'}")
                st.caption(f"Run started: {source.fetched_at} · cache age: {source.cache_age_seconds:.0f}s")
                if source.error:
                    st.caption(f"Reason: {source.error}")
                observed = {key: value for key, value in source.features.items() if value is not None}
                missing = [key for key, value in source.features.items() if value is None]
                if observed and source.status == "available":
                    st.json(observed, expanded=False)
                if missing:
                    st.caption("Missing fields: " + ", ".join(missing))
                if source.name == "SEC EDGAR" and source.status == "available":
                    st.caption("Recent filings only; this panel is not a complete historical archive.")


def show_forecasts(snapshot: ResearchSnapshot) -> None:
    st.subheader("Market-only forecasts")
    st.caption(
        "Prices use adjusted daily closes. Forecasts are research prototypes, "
        "not calibrated probabilities or trading signals."
    )
    direction = snapshot.direction
    if direction.get("success"):
        a, b, c = st.columns(3)
        a.metric("Next-session direction", direction["direction"].title())
        b.metric("P(up), uncalibrated", f"{direction['probability_up']:.1%}")
        c.metric("Training rows", direction["n_training_samples"])
        st.caption(f"Logistic regression · last observed session {direction['effective_date']}")
    else:
        st.warning(f"Direction forecast unavailable: {direction.get('error', 'unknown error')}")

    comparison = snapshot.values
    if snapshot.value_error:
        st.warning(f"Value forecasts unavailable: {snapshot.value_error}")
    elif comparison is not None:
        models = [model for model in comparison.models if not model.degraded and model.baseline_trajectory]
        for model in comparison.models:
            if model.degraded:
                st.warning(f"{model.model_name} unavailable: {model.reason}")
        if models:
            paths = pd.DataFrame({
                "Future session": range(1, comparison.horizon_days + 1),
                **{model.model_name: model.baseline_trajectory for model in models},
            })
            st.markdown("**Seven-session adjusted-close projections**")
            st.line_chart(paths, x="Future session", y=[model.model_name for model in models],
                          alt="Adjusted-close projections from the available market-only models")
            metrics = pd.DataFrame([
                {"Model": model.model_name, "Projected session 7": model.baseline_pred,
                 "Holdout MAE": model.baseline_metrics.mae,
                 "Holdout rows": model.baseline_metrics.n_samples}
                for model in models
            ])
            st.dataframe(metrics, hide_index=True,
                         alt="Projected seventh-session prices and holdout errors by model")
            st.caption(
                "Holdout errors are diagnostics only. ARIMA and smoothing use a multi-step "
                "holdout; tree models use observed lag inputs. These errors are not a fair model ranking."
            )
        else:
            st.warning("No value model produced a valid forecast.")

    st.info(
        "Live augmented forecasts are unavailable. A separate historical SEC metadata pilot "
        "found no consistent predictive improvement. Current Reddit, news, and Finviz observations "
        "cannot be reused as historical training rows."
    )


st.title("Equity research snapshot")
st.write("Market-only model prototypes alongside recent Reddit, news, Finviz, and SEC observations.")

with st.form("research_request"):
    ticker = st.selectbox("Ticker", supported_tickers(), index=supported_tickers().index("AAPL"))
    submitted = st.form_submit_button("Run research", type="primary")

if submitted:
    try:
        with st.spinner("Loading market history and available sources..."):
            st.session_state["research_snapshot"] = load_snapshot(ticker)
    except Exception as exc:
        st.session_state.pop("research_snapshot", None)
        st.error(f"Research run failed: {exc}")

snapshot = st.session_state.get("research_snapshot")
if snapshot is not None:
    st.caption(f"{snapshot.company} · {snapshot.ticker} · retrieved {snapshot.fetched_at}")
    history = pd.DataFrame([
        {"Session": row.date, "Adjusted close": row.adj_close}
        for row in snapshot.market[-90:]
    ])
    st.line_chart(history, x="Session", y="Adjusted close",
                  alt="Recent adjusted closing prices for the selected ticker")
    st.caption(
        f"Market source: {snapshot.market_ingestion.source} · "
        f"{len(snapshot.market)} sessions · latest {snapshot.market[-1].date} · "
        f"cache age {snapshot.market_ingestion.staleness_seconds:.0f}s"
    )
    show_forecasts(snapshot)
    show_sources(snapshot)
