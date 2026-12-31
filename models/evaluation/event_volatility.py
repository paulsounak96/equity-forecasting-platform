"""Locked, paired evaluation for the 8-K event-volatility question."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MARKET_COLUMNS = (
    "market_return_1d", "market_return_5d", "market_return_20d",
    "market_vol_5d", "market_vol_20d", "market_vol_60d",
    "market_volume_z_20d", "filing_count",
)
ITEM_COLUMNS = (
    "item_202", "item_101", "item_502", "item_701", "item_801", "item_other",
)
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def _pipeline(alpha: float):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def _predict(model, features: pd.DataFrame) -> np.ndarray:
    # Fixed transform; a five-session daily volatility cannot be negative.
    return np.exp(np.clip(model.predict(features), -20, 2))


def _scores(y: np.ndarray, persistence: np.ndarray, market: np.ndarray,
            augmented: np.ndarray) -> dict:
    if not len(y):
        return {"rows": 0, "persistence_mae": None, "market_mae": None,
                "sec_item_mae": None, "market_minus_sec_item_mae": None}
    persistence_mae = float(np.mean(np.abs(y - persistence)))
    market_mae = float(np.mean(np.abs(y - market)))
    item_mae = float(np.mean(np.abs(y - augmented)))
    return {
        "rows": len(y),
        "persistence_mae": persistence_mae,
        "market_mae": market_mae,
        "sec_item_mae": item_mae,
        "market_minus_sec_item_mae": market_mae - item_mae,
        "relative_mae_improvement_pct": 100 * (market_mae - item_mae) / market_mae
        if market_mae else None,
        "persistence_rmse": float(np.sqrt(np.mean((y - persistence) ** 2))),
        "market_rmse": float(np.sqrt(np.mean((y - market) ** 2))),
        "sec_item_rmse": float(np.sqrt(np.mean((y - augmented) ** 2))),
    }


def _month_bootstrap(predictions: pd.DataFrame, reference: str, challenger: str,
                     repeats: int = 2000) -> dict:
    """Resample whole calendar months, retaining all tickers within a month."""
    loss_delta = (np.abs(predictions["actual"] - predictions[reference])
                  - np.abs(predictions["actual"] - predictions[challenger]))
    groups = [loss_delta.iloc[positions].to_numpy()
              for _, positions in predictions.groupby(predictions["session"].str[:7]).indices.items()]
    if len(groups) < 2:
        raise ValueError("At least two held-out calendar months are required")
    rng = np.random.default_rng(42)
    draws = np.empty(repeats)
    for i in range(repeats):
        sampled = rng.integers(0, len(groups), size=len(groups))
        values = np.concatenate([groups[index] for index in sampled])
        draws[i] = float(values.mean())
    return {
        "unit": "calendar_month_all_tickers",
        "months": len(groups),
        "repeats": repeats,
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
    }


def evaluate_event_volatility(panel: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Tune on 2024 only, then compare both arms once on 2025-2026 events."""
    required = {"ticker", "sector", "session", "target_end_session", "realized_vol_5d",
                *MARKET_COLUMNS, *ITEM_COLUMNS}
    if panel.empty or not required.issubset(panel.columns):
        raise ValueError(f"Event panel lacks required columns: {sorted(required - set(panel.columns))}")
    if panel.duplicated(["ticker", "session"]).any():
        raise ValueError("Duplicate ticker-session events")
    if not np.isfinite(panel["realized_vol_5d"]).all() or (panel["realized_vol_5d"] < 0).any():
        raise ValueError("Invalid realized volatility")
    frame = panel.reset_index(drop=True).copy()
    frame["month"] = frame["session"].str[5:7]
    controls = pd.get_dummies(frame[["ticker", "month"]], dtype=float)
    market_x = pd.concat([frame[list(MARKET_COLUMNS)], controls], axis=1)
    item_x = pd.concat([market_x, frame[list(ITEM_COLUMNS)]], axis=1)
    target = frame["realized_vol_5d"].to_numpy(dtype=float)

    validation = (frame["session"] >= "2024-01-01") & (frame["session"] < "2025-01-01")
    final = (frame["session"] >= "2025-01-01") & (frame["session"] <= "2026-12-22")
    if validation.sum() < 30 or final.sum() < 30:
        raise ValueError("Validation or final holdout has too few events")
    first_val = frame.loc[validation, "session"].min()
    first_final = frame.loc[final, "session"].min()
    dev_train = frame["target_end_session"] < first_val
    final_train = frame["target_end_session"] < first_final
    if dev_train.sum() < 100:
        raise ValueError("Development training period has too few events")

    fitted = {}
    chosen_alpha = {}
    validation_mae = {}
    for name, features in (("market", market_x), ("sec_item", item_x)):
        candidates = []
        for alpha in ALPHAS:
            model = _pipeline(alpha)
            model.fit(features.loc[dev_train], np.log(np.maximum(target[dev_train], 1e-8)))
            prediction = _predict(model, features.loc[validation])
            candidates.append((float(np.mean(np.abs(target[validation] - prediction))), alpha))
        best_mae, alpha = min(candidates)
        chosen_alpha[name] = alpha
        validation_mae[name] = best_mae
        model = _pipeline(alpha)
        model.fit(features.loc[final_train], np.log(np.maximum(target[final_train], 1e-8)))
        fitted[name] = model

    held = frame.loc[final, ["ticker", "sector", "session", "target_end_session", "item_202"]].copy()
    held["actual"] = target[final]
    held["persistence_pred"] = frame.loc[final, "market_vol_20d"].to_numpy()
    held["market_pred"] = _predict(fitted["market"], market_x.loc[final])
    held["sec_item_pred"] = _predict(fitted["sec_item"], item_x.loc[final])
    held = held.reset_index(drop=True)

    def score_rows(rows: pd.DataFrame) -> dict:
        return _scores(rows["actual"].to_numpy(), rows["persistence_pred"].to_numpy(),
                       rows["market_pred"].to_numpy(), rows["sec_item_pred"].to_numpy())

    overall = score_rows(held)
    per_year = {year: score_rows(group) for year, group in held.groupby(held["session"].str[:4])}
    per_sector = {sector: score_rows(group) for sector, group in held.groupby("sector")}
    without_earnings = score_rows(held.loc[held["item_202"] == 0])
    interval = _month_bootstrap(held, "market_pred", "sec_item_pred")
    persistence_interval = _month_bootstrap(held, "persistence_pred", "market_pred")

    # Diagnostic only: test whether the fixed SEC model relies on event-specific
    # item assignments, while retaining ticker/year frequencies and co-occurrences.
    shuffled_mae = []
    final_items = item_x.loc[final].reset_index(drop=True).copy()
    groups = held.groupby(["ticker", held["session"].str[:4]]).indices
    rng = np.random.default_rng(43)
    for _ in range(100):
        shuffled = final_items.copy()
        for positions in groups.values():
            shuffled.iloc[positions, shuffled.columns.get_indexer(ITEM_COLUMNS)] = (
                final_items.iloc[rng.permutation(positions),
                                 final_items.columns.get_indexer(ITEM_COLUMNS)].to_numpy()
            )
        prediction = _predict(fitted["sec_item"], shuffled)
        shuffled_mae.append(float(np.mean(np.abs(held["actual"].to_numpy() - prediction))))

    convincing = bool(
        overall["sec_item_mae"] < overall["market_mae"]
        and overall["sec_item_mae"] < overall["persistence_mae"]
        and interval["lower_95"] > 0
        and all(result["market_minus_sec_item_mae"] > 0 for result in per_year.values())
    )
    report = {
        "protocol": "fixed_8k_event_five_session_volatility_v1",
        "alpha_grid": list(ALPHAS),
        "chosen_alpha": chosen_alpha,
        "validation_mae": validation_mae,
        "development_train_rows": int(dev_train.sum()),
        "final_train_rows": int(final_train.sum()),
        "validation_rows": int(validation.sum()),
        "holdout_rows": len(held),
        "development_latest_target": frame.loc[dev_train, "target_end_session"].max(),
        "final_train_latest_target": frame.loc[final_train, "target_end_session"].max(),
        "first_validation_origin": first_val,
        "first_holdout_origin": first_final,
        "overall": overall,
        "paired_month_bootstrap": interval,
        "persistence_minus_market_month_bootstrap": persistence_interval,
        "by_year": per_year,
        "by_sector": per_sector,
        "excluding_item_202": without_earnings,
        "item_permutation_mae_mean": float(np.mean(shuffled_mae)),
        "convincing_incremental_lift": convincing,
    }
    return report, held
