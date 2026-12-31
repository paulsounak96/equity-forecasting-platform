"""The app should make the observed-to-projected boundary unambiguous."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest

from ingestion.market import IngestionResult, MarketSnapshot
from models.forecasting.train_forecast import ForecastComparison, ModelForecastOutput
from pipelines.research_snapshot import ResearchSnapshot


def test_historical_study_shows_paired_holdout_result():
    app = AppTest.from_file("../app.py", default_timeout=10).run()
    app.segmented_control(key="research_view").set_value("Historical study").run()

    assert not app.exception
    assert app.metric[0].value == "550"
    assert app.metric[1].value == "22.5% lower MAE"
    assert app.metric[2].value == "0.7% higher MAE"
    assert app.dataframe[0].value["MAE (percentage points)"].round(4).tolist() == [
        0.8249, 0.6391, 0.6436,
    ]
    assert "No demonstrated lift from SEC item codes" in app.info[0].value
    assert any("Earlier SEC direction pilot" in item.value for item in app.subheader)


def test_price_chart_joins_history_to_future_exchange_sessions():
    prices = [
        MarketSnapshot("AAPL", day, close, close, close, close, close, 1000)
        for day, close in (("2026-12-22", 100.0), ("2026-12-23", 101.0),
                           ("2026-12-24", 102.0))
    ]
    path = [103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0]
    forecast = ForecastComparison(
        ticker="AAPL", horizon_days=7, effective_date="2026-12-24",
        models=[ModelForecastOutput("ARIMA", baseline_pred=109.0,
                                    baseline_trajectory=path)],
    )
    snapshot = ResearchSnapshot(
        ticker="AAPL", company="Apple", market=prices,
        market_ingestion=IngestionResult("fixture", "AAPL", 3, 0,
                                         prices[0].date, prices[-1].date, 0),
        direction={"success": False, "error": "fixture"},
        values=forecast, value_error=None, sources=[], fetched_at="2026-12-24T22:00:00Z",
    )

    app = AppTest.from_file("../app.py", default_timeout=10)
    app.session_state["research_snapshot"] = snapshot
    app.run()

    assert not app.exception
    assert not app.info
    assert len(app.echarts_chart) == 1
    chart = app.echarts_chart[0]
    frame = chart.datasets[chart.spec["dataset"]["source"]["name"]]
    assert frame["Session"].tolist() == [
        "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
        "2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05", "2027-01-06",
    ]
    assert frame["Observed"].iloc[:3].tolist() == [100.0, 101.0, 102.0]
    assert frame["Observed"].iloc[3:].isna().all()
    assert frame["ARIMA"].iloc[:2].isna().all()
    assert frame["ARIMA"].iloc[2:].tolist() == [102.0, *path]
    assert chart.spec["series"][0]["markLine"]["data"][0]["xAxis"] == "2026-12-24"
