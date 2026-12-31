"""Streamlit view of market forecasts and current source observations."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from models.forecasting.train_forecast import ModelForecastOutput
from pipelines.historical_panel import nyse_schedule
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

    for start in range(0, len(snapshot.sources), 2):
        cols = st.columns(2)
        for col, source in zip(cols, snapshot.sources[start:start + 2]):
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


def price_chart_data(
    snapshot: ResearchSnapshot, models: list[ModelForecastOutput]
) -> pd.DataFrame:
    """Put projections on the same session clock as the observed closes."""
    history = snapshot.market[-40:]
    last_date = date.fromisoformat(history[-1].date)
    rows = [{"Session": row.date, "Observed": row.adj_close} for row in history]

    horizon = 0
    if models:
        horizon = len(models[0].baseline_trajectory)
        schedule = nyse_schedule(last_date + timedelta(days=1),
                                 last_date + timedelta(days=2 * horizon + 14))
        future_dates = [session.date().isoformat() for session in schedule.index[:horizon]]
        if len(future_dates) != horizon:
            raise ValueError("Exchange calendar did not cover the forecast horizon")
        rows.extend({"Session": day, "Observed": None} for day in future_dates)

    chart = pd.DataFrame(rows)
    for model in models:
        if len(model.baseline_trajectory) != horizon:
            raise ValueError(f"Incomplete forecast path for {model.model_name}")
        chart[model.model_name] = ([None] * (len(history) - 1)
                                   + [history[-1].adj_close]
                                   + model.baseline_trajectory)
    return chart


def show_price_chart(snapshot: ResearchSnapshot, models: list[ModelForecastOutput]) -> None:
    st.subheader("Adjusted closes and seven-session projections" if models else "Adjusted closes")
    chart = price_chart_data(snapshot, models)
    last_observed = snapshot.market[-1].date
    observed = {
        "name": "Observed",
        "type": "line",
        "encode": {"x": "Session", "y": "Observed"},
        "showSymbol": False,
    }
    if models:
        first_future = chart.iloc[-len(models[0].baseline_trajectory)]["Session"]
        observed["markLine"] = {
            "symbol": "none",
            "data": [{"name": "Last observed close", "xAxis": last_observed}],
        }
        observed["markArea"] = {
            "label": {"position": "top"},
            "data": [[{"name": "Projection", "xAxis": first_future},
                      {"xAxis": chart.iloc[-1]["Session"]}]],
        }
    series = [observed] + [
        {
            "name": model.model_name,
            "type": "line",
            "encode": {"x": "Session", "y": model.model_name},
            "connectNulls": False,
            "showSymbol": True,
            "lineStyle": {"type": "dashed"},
        }
        for model in models
    ]
    st.echarts_chart(
        {
            "dataset": {"source": chart},
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "grid": {"top": 55, "bottom": 35, "left": 65, "right": 20},
            "xAxis": {"type": "category", "name": "Trading session"},
            "yAxis": {"type": "value", "name": "Adjusted close ($)", "scale": True},
            "series": series,
        },
        height=430,
        alt=(f"Observed adjusted closes through {last_observed}, followed by "
             f"seven trading-session market-only projections for {snapshot.ticker}"
             if models else f"Observed adjusted closes through {last_observed} for {snapshot.ticker}"),
    )
    if models:
        st.caption("Solid line: observed closes. Dashed lines: model projections. "
                   "The shaded area begins with the first unobserved trading session; "
                   "each path starts at the last observed close.")
    st.caption(
        f"Market source: {snapshot.market_ingestion.source} · "
        f"{len(snapshot.market)} sessions · latest {last_observed} · "
        f"cache age {snapshot.market_ingestion.staleness_seconds:.0f}s"
    )


def show_forecasts(snapshot: ResearchSnapshot) -> None:
    st.subheader("Market-only forecasts")
    st.caption(
        "Prices use adjusted daily closes. Forecasts are research prototypes, "
        "not calibrated probabilities or trading signals."
    )
    comparison = snapshot.values
    models = ([model for model in comparison.models
               if not model.degraded and model.baseline_trajectory]
              if comparison is not None else [])
    show_price_chart(snapshot, models)

    direction = snapshot.direction
    if direction.get("success"):
        a, b, c = st.columns(3)
        a.metric("Next-session direction", direction["direction"].title())
        b.metric("P(up), uncalibrated", f"{direction['probability_up']:.1%}")
        c.metric("Training rows", direction["n_training_samples"])
        st.caption(f"Logistic regression · last observed session {direction['effective_date']}")
    else:
        st.warning(f"Direction forecast unavailable: {direction.get('error', 'unknown error')}")

    if snapshot.value_error:
        st.warning(f"Value forecasts unavailable: {snapshot.value_error}")
    elif comparison is not None:
        for model in comparison.models:
            if model.degraded:
                st.warning(f"{model.model_name} unavailable: {model.reason}")
        if models:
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


def show_historical_study() -> None:
    """Display the recorded holdout result without rerunning the data providers."""
    result_path = Path(__file__).parent / "docs" / "event_volatility_results.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evaluation = result["evaluation"]
    overall = evaluation["overall"]

    st.header("Historical SEC event study")
    st.write(
        "After an 8-K filing, do its item codes help forecast the size of price "
        "moves over the next five trading sessions? This is a fixed historical "
        "comparison across 24 companies, not a forecast for the ticker selected "
        "in the live view."
    )
    a, b, c = st.columns(3)
    a.metric("Held-out filing events", f"{overall['rows']:,}")
    market_gain = 100 * (1 - overall["market_mae"] / overall["persistence_mae"])
    item_cost = 100 * (overall["sec_item_mae"] / overall["market_mae"] - 1)
    b.metric("Market model vs persistence", f"{market_gain:.1f}% lower MAE")
    c.metric("SEC item codes vs market model", f"{item_cost:.1f}% higher MAE")

    st.subheader("2025–2026 holdout error")
    errors = pd.DataFrame([
        {"Model": "Trailing-volatility persistence", "MAE (percentage points)": 100 * overall["persistence_mae"]},
        {"Model": "Market and filing-event context", "MAE (percentage points)": 100 * overall["market_mae"]},
        {"Model": "Market, event, and SEC item codes", "MAE (percentage points)": 100 * overall["sec_item_mae"]},
    ])
    st.dataframe(
        errors,
        hide_index=True,
        column_config={"MAE (percentage points)": st.column_config.NumberColumn(format="%.4f")},
        alt="Mean absolute error for three historical event-volatility forecasts",
    )
    interval = evaluation["paired_month_bootstrap"]
    st.info(
        "**No demonstrated lift from SEC item codes.** The paired market-minus-item "
        f"MAE difference was {100 * overall['market_minus_sec_item_mae']:+.4f} "
        "percentage points. A calendar-month bootstrap interval was "
        f"{100 * interval['lower_95']:+.4f} to {100 * interval['upper_95']:+.4f} "
        "percentage points, crossing zero. The item-code model was worse in "
        "both holdout years."
    )
    st.caption(
        "Daily-scale realized-volatility target; lower MAE is better. Both ridge "
        "models use the same event rows and know an 8-K occurred. The item model "
        "alone adds disclosure categories. Results are from the recorded "
        f"{result['generated_at'][:10]} run, not refreshed when you choose a ticker."
    )
    st.caption("Full protocol, diagnostics, and limits: docs/event_volatility_experiment.md")
    st.divider()
    st.subheader("Earlier SEC direction pilot")
    st.write(
        "A separate five-ticker backtest compared next-session direction models "
        "with and without dated SEC form counts and recency. Across three test "
        "windows, the SEC fields showed no consistent improvement. This pilot "
        "has a different target and cohort from the 8-K study above."
    )
    st.caption("Pilot protocol and results: docs/historical_experiment.md")


st.title("Equity research snapshot")
st.caption("Live market forecasts and current source observations, with a separate historical SEC study.")
view = st.segmented_control(
    "View", ["Live ticker", "Historical study"], default="Live ticker", key="research_view"
)

if view == "Historical study":
    show_historical_study()
else:
    with st.expander("Why are alternative sources shown separately?"):
        st.markdown(
            "Live forecasts use market prices only. Reddit, news, and Finviz provide "
            "current observations, without the dated history needed for a fair backtest. "
            "The historical study above tests dated SEC metadata separately."
        )

    with st.form("research_request"):
        tickers = supported_tickers()
        ticker = st.selectbox("Ticker", tickers, index=tickers.index("AAPL"))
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
        show_forecasts(snapshot)
        show_sources(snapshot)
