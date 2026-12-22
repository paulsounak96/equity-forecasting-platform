"""Time-series stock value forecasting models.

Adds explicit future price forecasting alongside binary direction classification.
Models implemented:
1. ARIMA
2. Random Forest Regressor
3. XGBoost Regressor
4. Exponential Smoothing

Design:
- Baseline forecasts use market-only lag features.
- Augmented forecasts add alternative feature signals as exogenous regressors.
- Rolling backtest is used for honest error comparison.
"""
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
    alt_features: dict[str, float | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build supervised dataset for next-day close forecasting.

    X uses lagged closes and lagged returns. Optionally appends alt features.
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

    alt_keys = []
    if alt_features:
        alt_keys = sorted(alt_features.keys())
        feature_names.extend([f"alt_{k}" for k in alt_keys])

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

        # Alternative features (constant for the run in v1)
        if alt_keys:
            for k in alt_keys:
                v = alt_features.get(k)
                row.append(float(v) if v is not None else 0.0)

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


def _forecast_arima(y_train: np.ndarray, steps: int, exog_train: np.ndarray | None = None, exog_test: np.ndarray | None = None) -> np.ndarray:
    """ARIMA forecast (fallback to naive if unavailable)."""
    try:
        from statsmodels.tsa.arima.model import ARIMA

        if len(y_train) < 20:
            raise ValueError("insufficient_points_for_arima")

        model = ARIMA(y_train, order=(2, 1, 2), exog=exog_train)
        fitted = model.fit()
        preds = fitted.forecast(steps=steps, exog=exog_test)
        return np.array(preds, dtype=float)
    except Exception:
        # fallback: last value persistence
        if len(y_train) == 0:
            return np.zeros(steps)
        return np.full(steps, float(y_train[-1]))


def _forecast_exp_smoothing(y_train: np.ndarray, steps: int) -> np.ndarray:
    """Exponential smoothing forecast."""
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        if len(y_train) < 12:
            raise ValueError("insufficient_points_for_exp_smoothing")

        model = ExponentialSmoothing(y_train, trend="add", seasonal=None, damped_trend=True)
        fit = model.fit(optimized=True)
        preds = fit.forecast(steps)
        return np.array(preds, dtype=float)
    except Exception:
        if len(y_train) == 0:
            return np.zeros(steps)
        return np.full(steps, float(y_train[-1]))


def _forecast_random_forest(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Random Forest regressor forecast."""
    try:
        from sklearn.ensemble import RandomForestRegressor

        if len(X_train) < 20:
            raise ValueError("insufficient_points_for_rf")

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42,
        )
        model.fit(X_train, y_train)
        return np.array(model.predict(X_test), dtype=float)
    except Exception:
        if len(y_train) == 0:
            return np.zeros(len(X_test))
        return np.full(len(X_test), float(y_train[-1]))


def _forecast_xgboost(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """XGBoost regressor forecast."""
    try:
        import xgboost as xgb

        if len(X_train) < 20:
            raise ValueError("insufficient_points_for_xgboost")

        model = xgb.XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        model.fit(X_train, y_train)
        return np.array(model.predict(X_test), dtype=float)
    except Exception:
        if len(y_train) == 0:
            return np.zeros(len(X_test))
        return np.full(len(X_test), float(y_train[-1]))


def compare_value_forecasts(
    ticker: str,
    closes: list[float],
    effective_date: str,
    alt_features: dict[str, float | None] | None = None,
    horizon_days: int = 1,
    test_size: int = 20,
) -> ForecastComparison:
    """Train/evaluate baseline vs augmented value forecasting models.

    Baseline: market-only features.
    Augmented: market + alternative features.

    Returns outputs for:
    - ARIMA
    - Exponential Smoothing
    - Random Forest
    - XGBoost
    """
    close_arr = np.array(closes, dtype=float)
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

    # A latest-only alternative snapshot has no historical observation time.
    # It cannot be repeated across training and test rows without leakage.
    alt_features = None

    # Build supervised datasets
    X_base, y, _ = _build_regression_dataset(close_arr, lag_days=5, alt_features=None)
    X_aug, y_aug, _ = _build_regression_dataset(close_arr, lag_days=5, alt_features=alt_features or {})

    # Align lengths conservatively
    n = min(len(X_base), len(X_aug), len(y), len(y_aug))
    X_base = X_base[:n]
    X_aug = X_aug[:n]
    y = y[:n]

    Xb_train, Xb_test, y_train, y_test = _train_test_split_time(X_base, y, test_size=test_size)
    Xa_train, Xa_test, ya_train, ya_test = _train_test_split_time(X_aug, y, test_size=test_size)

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

    outputs: list[ModelForecastOutput] = []

    # ARIMA
    arima_base_test = _forecast_arima(y_train, steps=len(y_test))
    # For augmented ARIMA, use alt exog only if available
    exog_train = Xa_train[:, Xb_train.shape[1]:] if Xa_train.shape[1] > Xb_train.shape[1] else None
    exog_test = Xa_test[:, Xb_test.shape[1]:] if Xa_test.shape[1] > Xb_test.shape[1] else None
    arima_aug_test = _forecast_arima(y_train, steps=len(y_test), exog_train=exog_train, exog_test=exog_test)
    arima_out = ModelForecastOutput(
        model_name="ARIMA",
        baseline_pred=float(arima_base_test[-1]),
        augmented_pred=float(arima_aug_test[-1]),
        actual_last=float(y_test[-1]),
        delta_pred=float(arima_aug_test[-1] - arima_base_test[-1]),
        baseline_metrics=_safe_metrics(y_test, arima_base_test),
        augmented_metrics=_safe_metrics(y_test, arima_aug_test),
    )
    outputs.append(arima_out)

    # Exponential Smoothing (baseline only; augmented not native)
    exp_base_test = _forecast_exp_smoothing(y_train, steps=len(y_test))
    exp_out = ModelForecastOutput(
        model_name="ExponentialSmoothing",
        baseline_pred=float(exp_base_test[-1]),
        augmented_pred=float(exp_base_test[-1]),  # same model, no exogenous inputs
        actual_last=float(y_test[-1]),
        delta_pred=0.0,
        baseline_metrics=_safe_metrics(y_test, exp_base_test),
        augmented_metrics=_safe_metrics(y_test, exp_base_test),
    )
    outputs.append(exp_out)

    # Random Forest
    rf_base_test = _forecast_random_forest(Xb_train, y_train, Xb_test)
    rf_aug_test = _forecast_random_forest(Xa_train, ya_train, Xa_test)
    rf_out = ModelForecastOutput(
        model_name="RandomForest",
        baseline_pred=float(rf_base_test[-1]),
        augmented_pred=float(rf_aug_test[-1]),
        actual_last=float(y_test[-1]),
        delta_pred=float(rf_aug_test[-1] - rf_base_test[-1]),
        baseline_metrics=_safe_metrics(y_test, rf_base_test),
        augmented_metrics=_safe_metrics(y_test, rf_aug_test),
    )
    outputs.append(rf_out)

    # XGBoost
    xgb_base_test = _forecast_xgboost(Xb_train, y_train, Xb_test)
    xgb_aug_test = _forecast_xgboost(Xa_train, ya_train, Xa_test)
    xgb_out = ModelForecastOutput(
        model_name="XGBoost",
        baseline_pred=float(xgb_base_test[-1]),
        augmented_pred=float(xgb_aug_test[-1]),
        actual_last=float(y_test[-1]),
        delta_pred=float(xgb_aug_test[-1] - xgb_base_test[-1]),
        baseline_metrics=_safe_metrics(y_test, xgb_base_test),
        augmented_metrics=_safe_metrics(y_test, xgb_aug_test),
    )
    outputs.append(xgb_out)

    # ── Forward Trajectories (train on ALL data, forecast horizon_days) ──
    _add_trajectories(outputs, close_arr, X_base, X_aug, y, horizon_days)
    for model in outputs:
        model.baseline_pred = model.baseline_trajectory[-1]
        model.augmented_pred = model.augmented_trajectory[-1]
        model.actual_last = float(close_arr[-1])
        model.delta_pred = model.augmented_pred - model.baseline_pred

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
    X_aug: np.ndarray,
    y: np.ndarray,
    horizon_days: int,
    lag_days: int = 5,
) -> None:
    """Compute multi-day forward trajectories for each model.

    Trains on ALL available data and forecasts horizon_days into the future.
    Modifies outputs in-place by setting baseline_trajectory / augmented_trajectory.
    """
    n_alt = X_aug.shape[1] - X_base.shape[1]
    current_market = np.array(
        [close_arr[-i] for i in range(1, lag_days + 1)]
        + [np.log(close_arr[-i] / close_arr[-i - 1]) for i in range(1, lag_days + 1)],
        dtype=float,
    )
    current_base = current_market
    current_aug = np.concatenate((current_market, X_aug[-1, 2 * lag_days:]))

    # ARIMA
    arima_base_traj = _forecast_arima(y, steps=horizon_days).tolist()
    if n_alt > 0:
        exog_all = X_aug[:, X_base.shape[1]:]
        exog_fwd = np.tile(exog_all[-1:], (horizon_days, 1))
        arima_aug_traj = _forecast_arima(y, steps=horizon_days, exog_train=exog_all, exog_test=exog_fwd).tolist()
    else:
        arima_aug_traj = arima_base_traj
    outputs[0].baseline_trajectory = arima_base_traj
    outputs[0].augmented_trajectory = arima_aug_traj

    # Exponential Smoothing (no exog support)
    exp_traj = _forecast_exp_smoothing(y, steps=horizon_days).tolist()
    outputs[1].baseline_trajectory = exp_traj
    outputs[1].augmented_trajectory = exp_traj

    # Random Forest
    try:
        from sklearn.ensemble import RandomForestRegressor
        rf_b = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42)
        rf_b.fit(X_base, y)
        outputs[2].baseline_trajectory = _recursive_ml_forecast(rf_b, current_base, horizon_days, lag_days)

        rf_a = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42)
        rf_a.fit(X_aug, y)
        outputs[2].augmented_trajectory = _recursive_ml_forecast(rf_a, current_aug, horizon_days, lag_days)
    except Exception:
        fallback = [float(y[-1])] * horizon_days
        outputs[2].baseline_trajectory = fallback
        outputs[2].augmented_trajectory = fallback

    # XGBoost
    try:
        import xgboost as xgb
        xgb_b = xgb.XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05,
                                   subsample=0.9, colsample_bytree=0.9,
                                   objective="reg:squarederror", random_state=42)
        xgb_b.fit(X_base, y)
        outputs[3].baseline_trajectory = _recursive_ml_forecast(xgb_b, current_base, horizon_days, lag_days)

        xgb_a = xgb.XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05,
                                   subsample=0.9, colsample_bytree=0.9,
                                   objective="reg:squarederror", random_state=42)
        xgb_a.fit(X_aug, y)
        outputs[3].augmented_trajectory = _recursive_ml_forecast(xgb_a, current_aug, horizon_days, lag_days)
    except Exception:
        fallback = [float(y[-1])] * horizon_days
        outputs[3].baseline_trajectory = fallback
        outputs[3].augmented_trajectory = fallback
