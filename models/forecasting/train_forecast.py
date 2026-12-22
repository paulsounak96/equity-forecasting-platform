"""Market-only value forecasting prototypes and chronological holdout diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np


@dataclass
class ForecastMetrics:
    """Regression metrics for a model."""
    mae: float | None = None
    rmse: float | None = None
    mape: float | None = None
    n_samples: int = 0


@dataclass
class ModelForecastOutput:
    """Forecast output for one model."""
    model_name: str
    baseline_pred: float | None = None
    augmented_pred: float | None = None
    actual_last: float | None = None
    delta_pred: float | None = None
    baseline_metrics: ForecastMetrics = field(default_factory=ForecastMetrics)
    augmented_metrics: ForecastMetrics = field(default_factory=ForecastMetrics)
    baseline_trajectory: list[float] = field(default_factory=list)
    augmented_trajectory: list[float] = field(default_factory=list)
    degraded: bool = False
    reason: str = ""


@dataclass
class ForecastComparison:
    """All model outputs for a ticker."""
    ticker: str
    horizon_days: int
    effective_date: str
    models: list[ModelForecastOutput]


def _failure_reason(stage: str, exc: Exception) -> str:
    detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    return f"{stage}:{detail}"


def _safe_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ForecastMetrics:
    """Compute MAE/RMSE/MAPE safely."""
    if len(y_true) == 0:
        return ForecastMetrics(n_samples=0)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.where(np.abs(y_true) < 1e-8, np.nan, np.abs(y_true))
    mape = float(np.nanmean(np.abs(err) / denom) * 100) if np.any(~np.isnan(denom)) else None
    return ForecastMetrics(mae=round(mae, 4), rmse=round(rmse, 4), mape=round(mape, 4) if mape is not None else None, n_samples=len(y_true))


def _build_regression_dataset(
    closes: np.ndarray,
    lag_days: int = 5,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build supervised dataset for next-day close forecasting.

    X uses lagged closes and lagged returns.
    y is next-day close.
    """
    if len(closes) <= lag_days + 1:
        return np.empty((0, 0)), np.empty((0,)), []

    log_returns = np.diff(np.log(closes + 1e-10))

    feature_names = []
    for i in range(1, lag_days + 1):
        feature_names.append(f"close_lag_{i}")
    for i in range(1, lag_days + 1):
        feature_names.append(f"ret_lag_{i}")

    X_rows: list[list[float]] = []
    y_rows: list[float] = []

    # t indexes target day; features use t-1..t-lag
    for t in range(lag_days + 1, len(closes)):
        row: list[float] = []

        # Lagged closes
        for i in range(1, lag_days + 1):
            row.append(float(closes[t - i]))

        # Lagged returns
        for i in range(1, lag_days + 1):
            ret_idx = t - i - 1  # because returns is shifted by 1
            if 0 <= ret_idx < len(log_returns):
                row.append(float(log_returns[ret_idx]))
            else:
                row.append(0.0)

        X_rows.append(row)
        y_rows.append(float(closes[t]))

    return np.array(X_rows), np.array(y_rows), feature_names


def _train_test_split_time(X: np.ndarray, y: np.ndarray, test_size: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Time-ordered split."""
    if len(X) <= test_size:
        return X, np.empty((0, X.shape[1])), y, np.empty((0,))
    split = len(X) - test_size
    return X[:split], X[split:], y[:split], y[split:]


def _recursive_ml_forecast(
    model,
    last_row: np.ndarray,
    steps: int,
    lag_days: int = 5,
) -> list[float]:
    """Recursively predict N steps forward with a fitted ML model.

    Shifts lagged close and return features forward at each step.
    Alt features (beyond 2*lag_days) remain constant.
    """
    preds: list[float] = []
    current = last_row.copy()
    n_market = 2 * lag_days  # close_lags + return_lags

    for _ in range(steps):
        pred = float(model.predict(current.reshape(1, -1))[0])
        if not np.isfinite(pred) or pred <= 0:
            raise ValueError("invalid_recursive_price")
        preds.append(pred)

        # Shift close lags: pred becomes lag_1, old lag_i -> lag_{i+1}
        prev_close = current[0]  # old close_lag_1
        new_close_lags = np.zeros(lag_days)
        new_close_lags[0] = pred
        new_close_lags[1:] = current[: lag_days - 1]

        # Shift return lags: log(pred/prev_close) becomes ret_lag_1
        new_ret = np.log(pred / (prev_close + 1e-10))
        new_ret_lags = np.zeros(lag_days)
        new_ret_lags[0] = new_ret
        new_ret_lags[1:] = current[lag_days : n_market - 1]

        current[:lag_days] = new_close_lags
        current[lag_days:n_market] = new_ret_lags
        # Alt features (positions n_market onward) stay constant

    return preds


def _forecast_arima(y_train: np.ndarray, steps: int) -> np.ndarray:
    """Fit ARIMA and forecast; fitting errors are reported by the caller."""
    import warnings

    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning

    if len(y_train) < 20:
        raise ValueError("insufficient_points_for_arima")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", EstimationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = ARIMA(y_train, order=(2, 1, 2)).fit()
    if not fitted.mle_retvals.get("converged", False):
        raise ValueError("arima_not_converged")
    return np.asarray(fitted.forecast(steps=steps), dtype=float)


def _forecast_exp_smoothing(y_train: np.ndarray, steps: int) -> np.ndarray:
    """Exponential smoothing forecast."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    if len(y_train) < 12:
        raise ValueError("insufficient_points_for_exp_smoothing")
    model = ExponentialSmoothing(y_train, trend="add", seasonal=None, damped_trend=True)
    return np.asarray(model.fit(optimized=True).forecast(steps), dtype=float)


def _forecast_random_forest(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Random Forest regressor forecast."""
    from sklearn.ensemble import RandomForestRegressor

    if len(X_train) < 20:
        raise ValueError("insufficient_points_for_rf")
    model = RandomForestRegressor(
        n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42,
    )
    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_test), dtype=float)


def _forecast_xgboost(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """XGBoost regressor forecast."""
    import xgboost as xgb

    if len(X_train) < 20:
        raise ValueError("insufficient_points_for_xgboost")
    model = xgb.XGBRegressor(
        n_estimators=250, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        objective="reg:squarederror", random_state=42,
    )
    model.fit(X_train, y_train)
    return np.asarray(model.predict(X_test), dtype=float)


def compare_value_forecasts(
    ticker: str,
    closes: list[float],
    effective_date: str,
    alt_features: dict[str, float | None] | None = None,
    horizon_days: int = 1,
    test_size: int = 20,
) -> ForecastComparison:
    """Train market-only value models and produce seven-session paths.

    ``alt_features`` is retained for older callers but ignored until a dated
    alternative-feature training panel exists. Augmented fields stay empty.
    """
    close_arr = np.array(closes, dtype=float)
    if horizon_days < 1 or horizon_days > 30:
        raise ValueError("horizon_days must be between 1 and 30")
    if test_size < 1:
        raise ValueError("test_size must be positive")
    if not np.all(np.isfinite(close_arr)) or np.any(close_arr <= 0):
        raise ValueError("closes must be finite positive prices")
    if len(close_arr) < 40:
        degraded_output = ModelForecastOutput(
            model_name="all",
            degraded=True,
            reason="insufficient_price_history",
            actual_last=float(close_arr[-1]) if len(close_arr) else None,
        )
        return ForecastComparison(
            ticker=ticker,
            horizon_days=horizon_days,
            effective_date=effective_date,
            models=[degraded_output],
        )

    # Build supervised datasets
    X_base, y, _ = _build_regression_dataset(close_arr, lag_days=5)
    Xb_train, Xb_test, y_train, y_test = _train_test_split_time(X_base, y, test_size=test_size)

    if len(y_test) == 0:
        degraded_output = ModelForecastOutput(
            model_name="all",
            degraded=True,
            reason="insufficient_test_window",
            actual_last=float(close_arr[-1]),
        )
        return ForecastComparison(
            ticker=ticker,
            horizon_days=horizon_days,
            effective_date=effective_date,
            models=[degraded_output],
        )

    holdout_models = (
        ("ARIMA", lambda: _forecast_arima(y_train, len(y_test))),
        ("ExponentialSmoothing", lambda: _forecast_exp_smoothing(y_train, len(y_test))),
        ("RandomForest", lambda: _forecast_random_forest(Xb_train, y_train, Xb_test)),
        ("XGBoost", lambda: _forecast_xgboost(Xb_train, y_train, Xb_test)),
    )
    outputs: list[ModelForecastOutput] = []
    for name, forecast in holdout_models:
        try:
            predictions = forecast()
            if len(predictions) != len(y_test) or not np.all(np.isfinite(predictions)) or np.any(predictions <= 0):
                raise ValueError("invalid_holdout_predictions")
            outputs.append(ModelForecastOutput(
                model_name=name,
                baseline_metrics=_safe_metrics(y_test, predictions),
                actual_last=float(y_test[-1]),
            ))
        except Exception as exc:
            outputs.append(ModelForecastOutput(
                model_name=name, degraded=True,
                reason=_failure_reason("holdout_failed", exc),
            ))

    # ── Forward Trajectories (train on ALL data, forecast horizon_days) ──
    _add_trajectories(outputs, close_arr, X_base, y, horizon_days)
    for model in outputs:
        if model.baseline_trajectory:
            model.baseline_pred = model.baseline_trajectory[-1]
        model.actual_last = float(close_arr[-1])

    return ForecastComparison(
        ticker=ticker,
        horizon_days=horizon_days,
        effective_date=effective_date,
        models=outputs,
    )


def _add_trajectories(
    outputs: list[ModelForecastOutput],
    close_arr: np.ndarray,
    X_base: np.ndarray,
    y: np.ndarray,
    horizon_days: int,
    lag_days: int = 5,
) -> None:
    """Fit each surviving model on all prices and forecast forward."""
    current_market = np.array(
        [close_arr[-i] for i in range(1, lag_days + 1)]
        + [np.log(close_arr[-i] / close_arr[-i - 1]) for i in range(1, lag_days + 1)],
        dtype=float,
    )

    def forest_path() -> list[float]:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42,
        )
        model.fit(X_base, y)
        return _recursive_ml_forecast(model, current_market, horizon_days, lag_days)

    def xgboost_path() -> list[float]:
        import xgboost as xgb

        model = xgb.XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", random_state=42,
        )
        model.fit(X_base, y)
        return _recursive_ml_forecast(model, current_market, horizon_days, lag_days)

    forward_models = {
        "ARIMA": lambda: _forecast_arima(y, horizon_days),
        "ExponentialSmoothing": lambda: _forecast_exp_smoothing(y, horizon_days),
        "RandomForest": forest_path,
        "XGBoost": xgboost_path,
    }
    for output in outputs:
        if output.degraded:
            continue
        try:
            path = np.asarray(forward_models[output.model_name](), dtype=float)
            if len(path) != horizon_days or not np.all(np.isfinite(path)) or np.any(path <= 0):
                raise ValueError("invalid_forward_predictions")
            output.baseline_trajectory = path.tolist()
        except Exception as exc:
            output.degraded = True
            output.reason = _failure_reason("forward_fit_failed", exc)
