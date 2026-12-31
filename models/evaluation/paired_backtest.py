"""Paired expanding-window direction tests on one dated panel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


MARKET_COLUMNS = (
    "market_return_1d", "market_return_5d", "market_return_20d",
    "market_volatility_20d", "market_volume_z_20d",
)
SEC_COLUMNS = (
    "sec_10k_30d", "sec_10q_30d", "sec_8k_30d",
    "sec_days_since_last", "sec_event_session", "sec_no_prior_filing",
    "sec_missing_acceptance_30d",
)


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict:
    if len(y) == 0:
        return {"n": 0, "positive_rate": None, "auc": None,
                "balanced_accuracy": None, "brier": None}
    predicted = (probability >= 0.5).astype(int)
    return {
        "n": len(y),
        "positive_rate": round(float(np.mean(y)), 4),
        "auc": round(float(roc_auc_score(y, probability)), 4) if len(set(y)) == 2 else None,
        "balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 4)
        if len(set(y)) == 2 else None,
        "brier": round(float(brier_score_loss(y, probability)), 4),
    }


def _model(kind: str):
    if kind == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=42),
    )


def paired_backtest(panel: pd.DataFrame, n_splits: int = 3,
                    min_train_sessions: int = 504) -> dict:
    """Use identical ticker-date rows and split dates for every model."""
    if panel.empty:
        raise ValueError("Panel is empty")
    required = {"ticker", "session", "target_session", "target_up", *MARKET_COLUMNS, *SEC_COLUMNS}
    if not required.issubset(panel.columns):
        raise ValueError(f"Panel lacks columns: {sorted(required - set(panel.columns))}")
    if panel.duplicated(["ticker", "session"]).any():
        raise ValueError("Duplicate ticker-session rows")
    if not panel["target_up"].isin([0, 1]).all():
        raise ValueError("Target must be binary")
    if n_splits < 1 or min_train_sessions < 1:
        raise ValueError("Invalid split configuration")

    dates = sorted(panel["session"].unique())
    if len(dates) < min_train_sessions + n_splits * 20:
        raise ValueError("Too few exchange sessions for paired backtest")
    first_test = max(min_train_sessions, len(dates) // 2)
    test_groups = np.array_split(dates[first_test:], n_splits)

    ticker_columns = pd.get_dummies(panel["ticker"], prefix="ticker", dtype=float)
    x_market = pd.concat([panel[list(MARKET_COLUMNS)].reset_index(drop=True),
                          ticker_columns.reset_index(drop=True)], axis=1)
    x_augmented = pd.concat([x_market, panel[list(SEC_COLUMNS)].reset_index(drop=True)], axis=1)
    y = panel["target_up"].to_numpy(dtype=int)

    splits = []
    for group in test_groups:
        if len(group) < 20:
            raise ValueError("Test window is shorter than 20 sessions")
        test_start, test_end = str(group[0]), str(group[-1])
        train_mask = (panel["target_session"] < test_start).to_numpy()
        test_mask = panel["session"].isin(group).to_numpy()
        y_train, y_test = y[train_mask], y[test_mask]
        if len(set(y_train)) < 2:
            raise ValueError(f"Training target has one class before {test_start}")
        if len(y_test) == 0:
            raise ValueError(f"No test rows at {test_start}")

        scores = {}
        event_scores = {}
        event_mask = panel.loc[test_mask, "sec_event_session"].to_numpy(dtype=bool)

        def record(name: str, probability: np.ndarray) -> None:
            scores[name] = _metrics(y_test, probability)
            event_scores[name] = _metrics(y_test[event_mask], probability[event_mask])

        rate = float(np.mean(y_train))
        record("historical_rate", np.full(len(y_test), rate))
        for kind in ("logistic", "tree"):
            for source, x in (("market", x_market), ("market_sec", x_augmented)):
                model = _model(kind)
                model.fit(x.loc[train_mask], y_train)
                probability = model.predict_proba(x.loc[test_mask])[:, 1]
                record(f"{source}_{kind}", probability)

        deltas = {}
        for kind in ("logistic", "tree"):
            base, augmented = scores[f"market_{kind}"], scores[f"market_sec_{kind}"]
            deltas[kind] = {
                metric: round(augmented[metric] - base[metric], 4)
                if augmented[metric] is not None and base[metric] is not None else None
                for metric in ("auc", "balanced_accuracy", "brier")
            }
        splits.append({
            "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
            "train_target_latest": str(panel.loc[train_mask, "target_session"].max()),
            "test_start": test_start, "test_end": test_end,
            "event_rows": int(panel.loc[test_mask, "sec_event_session"].sum()),
            "metrics": scores, "event_only_metrics": event_scores,
            "augmented_minus_market": deltas,
        })
    return {"protocol": "expanding_train_purged_boundary_fixed_test_windows",
            "split_count": len(splits), "splits": splits}
