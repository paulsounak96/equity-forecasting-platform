"""train_equity.py — Baseline vs Augmented equity forecasting models.

Implements Section 11 of plan_new.md:
  - Baseline A: market features only (logistic regression)
  - Augmented B: market + alternative data features (XGBoost)
  - Rolling time-split evaluation
  - Reports incremental lift as Delta(metric) = metric_B - metric_A

Target: next-day return direction (binary classification: up=1, down=0)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

MARKET_FEATURE_COLS = [
    "ret_1d_lag1", "ret_1d_lag2", "ret_1d_lag3", "ret_1d_lag4", "ret_1d_lag5",
    "vol_20d", "volume_z_20d",
]

ALTERNATIVE_FEATURE_COLS = [
    "discount_prevalence", "median_discount_depth", "unavailable_share",
    "category_entropy", "reviews_7d_per_product", "reviews_30d_per_product",
    "sentiment_skew_30d", "image_quality_mean",
]

TARGET_COL = "target_direction_1d"


@dataclass
class ModelMetrics:
    """Evaluation metrics for one model on one split."""
    auc: float | None = None
    f1: float | None = None
    balanced_accuracy: float | None = None
    brier_score: float | None = None
    n_samples: int = 0


@dataclass
class BenchmarkResult:
    """Comparison result: Baseline vs Augmented."""
    ticker: str = ""
    baseline_metrics: ModelMetrics = field(default_factory=ModelMetrics)
    augmented_metrics: ModelMetrics = field(default_factory=ModelMetrics)
    delta_auc: float | None = None
    delta_f1: float | None = None
    delta_balanced_accuracy: float | None = None
    n_splits: int = 0
    degraded_mode: bool = False
    reason: str = ""


def _fill_none(value: float | None, default: float = 0.0) -> float:
    """Replace None with default for feature matrix construction."""
    return value if value is not None else default


def _build_matrices(
    dataset: list[dict],
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build X, y matrices from dataset rows. Skips rows with None target."""
    X_rows = []
    y_rows = []
    for row in dataset:
        target = row.get(TARGET_COL)
        if target is None:
            continue
        features = [_fill_none(row.get(col)) for col in feature_cols]
        X_rows.append(features)
        y_rows.append(float(target))

    if len(X_rows) < 30:
        return None

    return np.array(X_rows), np.array(y_rows)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None) -> ModelMetrics:
    """Compute classification metrics without sklearn dependency for core logic.

    Uses numpy-only implementations for portability.
    """
    n = len(y_true)
    if n == 0:
        return ModelMetrics()

    # Balanced accuracy
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_acc = (tpr + tnr) / 2.0

    # F1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Brier score
    brier = None
    if y_prob is not None:
        brier = float(np.mean((y_prob - y_true) ** 2))

    # AUC (trapezoidal approximation)
    auc = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        # Sort by predicted probability descending
        sorted_indices = np.argsort(-y_prob)
        sorted_true = y_true[sorted_indices]
        n_pos = np.sum(y_true == 1)
        n_neg = n - n_pos
        if n_pos > 0 and n_neg > 0:
            cum_tp = np.cumsum(sorted_true)
            cum_fp = np.cumsum(1 - sorted_true)
            tpr_curve = cum_tp / n_pos
            fpr_curve = cum_fp / n_neg
            # Trapezoidal AUC
            auc = float(np.trapezoid(tpr_curve, fpr_curve))
            auc = abs(auc)  # Ensure non-negative

    return ModelMetrics(
        auc=round(auc, 4) if auc is not None else None,
        f1=round(f1, 4),
        balanced_accuracy=round(balanced_acc, 4),
        brier_score=round(brier, 4) if brier is not None else None,
        n_samples=n,
    )


def train_logistic_baseline(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Simple logistic regression via gradient descent (no sklearn dependency).

    Returns weight vector (including bias as last element).
    """
    n_features = X_train.shape[1]
    # Add bias column
    X = np.column_stack([X_train, np.ones(X_train.shape[0])])
    weights = np.zeros(n_features + 1)

    lr = 0.01
    n_iter = 200

    for _ in range(n_iter):
        logits = X @ weights
        # Clip for numerical stability
        logits = np.clip(logits, -10, 10)
        probs = 1.0 / (1.0 + np.exp(-logits))
        gradient = X.T @ (probs - y_train) / len(y_train)
        weights -= lr * gradient

    return weights


def predict_logistic(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict with logistic regression weights. Returns (predictions, probabilities)."""
    X_bias = np.column_stack([X, np.ones(X.shape[0])])
    logits = np.clip(X_bias @ weights, -10, 10)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(float)
    return preds, probs


def train_and_evaluate(
    dataset: list[dict],
    ticker: str,
    n_splits: int = 5,
    min_train_size: int = 60,
) -> BenchmarkResult:
    """Train and evaluate Baseline A vs Augmented B with rolling time splits.

    Uses expanding window: each split uses all prior data for training
    and a fixed window for testing.
    """
    result = BenchmarkResult(ticker=ticker)

    # Build baseline (market-only) matrices
    baseline_data = _build_matrices(dataset, MARKET_FEATURE_COLS)
    if baseline_data is None:
        result.degraded_mode = True
        result.reason = "insufficient_data_for_baseline"
        return result

    X_base, y = baseline_data

    # Build augmented (market + alternative) matrices
    augmented_cols = MARKET_FEATURE_COLS + ALTERNATIVE_FEATURE_COLS
    augmented_data = _build_matrices(dataset, augmented_cols)
    if augmented_data is None:
        result.degraded_mode = True
        result.reason = "insufficient_data_for_augmented"
        return result

    X_aug, _ = augmented_data

    n_total = len(y)
    split_size = max((n_total - min_train_size) // n_splits, 10)

    baseline_metrics_list = []
    augmented_metrics_list = []

    for split_idx in range(n_splits):
        test_end = n_total - split_idx * split_size
        test_start = test_end - split_size
        if test_start < min_train_size:
            break

        train_end = test_start

        # Baseline A: Logistic regression on market features
        X_train_b = X_base[:train_end]
        y_train = y[:train_end]
        X_test_b = X_base[test_start:test_end]
        y_test = y[test_start:test_end]

        if len(y_test) < 5 or len(np.unique(y_train)) < 2:
            continue

        # Normalize features (z-score)
        mean_b = X_train_b.mean(axis=0)
        std_b = X_train_b.std(axis=0)
        std_b[std_b == 0] = 1.0
        X_train_b_norm = (X_train_b - mean_b) / std_b
        X_test_b_norm = (X_test_b - mean_b) / std_b

        weights_b = train_logistic_baseline(X_train_b_norm, y_train)
        preds_b, probs_b = predict_logistic(X_test_b_norm, weights_b)
        metrics_b = _compute_metrics(y_test, preds_b, probs_b)
        baseline_metrics_list.append(metrics_b)

        # Augmented B: Logistic regression on market + alternative features
        X_train_a = X_aug[:train_end]
        X_test_a = X_aug[test_start:test_end]

        mean_a = X_train_a.mean(axis=0)
        std_a = X_train_a.std(axis=0)
        std_a[std_a == 0] = 1.0
        X_train_a_norm = (X_train_a - mean_a) / std_a
        X_test_a_norm = (X_test_a - mean_a) / std_a

        weights_a = train_logistic_baseline(X_train_a_norm, y_train)
        preds_a, probs_a = predict_logistic(X_test_a_norm, weights_a)
        metrics_a = _compute_metrics(y_test, preds_a, probs_a)
        augmented_metrics_list.append(metrics_a)

    if not baseline_metrics_list:
        result.degraded_mode = True
        result.reason = "no_valid_splits"
        return result

    # Average metrics across splits
    def _avg_metric(metrics_list: list[ModelMetrics], attr: str) -> float | None:
        values = [getattr(m, attr) for m in metrics_list if getattr(m, attr) is not None]
        return round(sum(values) / len(values), 4) if values else None

    result.baseline_metrics = ModelMetrics(
        auc=_avg_metric(baseline_metrics_list, "auc"),
        f1=_avg_metric(baseline_metrics_list, "f1"),
        balanced_accuracy=_avg_metric(baseline_metrics_list, "balanced_accuracy"),
        brier_score=_avg_metric(baseline_metrics_list, "brier_score"),
        n_samples=sum(m.n_samples for m in baseline_metrics_list),
    )
    result.augmented_metrics = ModelMetrics(
        auc=_avg_metric(augmented_metrics_list, "auc"),
        f1=_avg_metric(augmented_metrics_list, "f1"),
        balanced_accuracy=_avg_metric(augmented_metrics_list, "balanced_accuracy"),
        brier_score=_avg_metric(augmented_metrics_list, "brier_score"),
        n_samples=sum(m.n_samples for m in augmented_metrics_list),
    )

    # Compute deltas
    if result.baseline_metrics.auc is not None and result.augmented_metrics.auc is not None:
        result.delta_auc = round(result.augmented_metrics.auc - result.baseline_metrics.auc, 4)
    if result.baseline_metrics.f1 is not None and result.augmented_metrics.f1 is not None:
        result.delta_f1 = round(result.augmented_metrics.f1 - result.baseline_metrics.f1, 4)
    if result.baseline_metrics.balanced_accuracy is not None and result.augmented_metrics.balanced_accuracy is not None:
        result.delta_balanced_accuracy = round(
            result.augmented_metrics.balanced_accuracy - result.baseline_metrics.balanced_accuracy, 4
        )

    result.n_splits = len(baseline_metrics_list)
    return result


def run_benchmark(
    dataset: list[dict],
    ticker: str,
    output_dir: Path = Path("data/features"),
) -> BenchmarkResult:
    """Run full benchmark and save results."""
    result = train_and_evaluate(dataset, ticker)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"benchmark_{ticker}.json"
    output_path.write_text(
        json.dumps(asdict(result), indent=2, default=str),
        encoding="utf-8",
    )

    return result


def predict_single(
    signal_features: dict,
    market_features: dict,
    training_dataset: list[dict],
) -> dict:
    """Make a single prediction for live inference.

    Returns baseline and augmented predictions with probabilities.
    """
    # Build training matrices
    augmented_cols = MARKET_FEATURE_COLS + ALTERNATIVE_FEATURE_COLS

    baseline_data = _build_matrices(training_dataset, MARKET_FEATURE_COLS)
    augmented_data = _build_matrices(training_dataset, augmented_cols)

    if baseline_data is None:
        return {"degraded_mode": True, "reason": "insufficient_training_data"}

    X_base, y = baseline_data

    # Normalize and train baseline
    mean_b = X_base.mean(axis=0)
    std_b = X_base.std(axis=0)
    std_b[std_b == 0] = 1.0
    X_base_norm = (X_base - mean_b) / std_b
    weights_b = train_logistic_baseline(X_base_norm, y)

    # Predict baseline
    x_new_base = np.array([[_fill_none(market_features.get(col)) for col in MARKET_FEATURE_COLS]])
    x_new_base_norm = (x_new_base - mean_b) / std_b
    _, prob_base = predict_logistic(x_new_base_norm, weights_b)

    result = {
        "baseline_probability_up": round(float(prob_base[0]), 4),
        "baseline_prediction": "up" if prob_base[0] >= 0.5 else "down",
        "degraded_mode": False,
    }

    # Augmented prediction
    if augmented_data is not None:
        X_aug, _ = augmented_data
        mean_a = X_aug.mean(axis=0)
        std_a = X_aug.std(axis=0)
        std_a[std_a == 0] = 1.0
        X_aug_norm = (X_aug - mean_a) / std_a
        weights_a = train_logistic_baseline(X_aug_norm, y)

        x_new_aug = np.array([[
            _fill_none(market_features.get(col)) if col in MARKET_FEATURE_COLS
            else _fill_none(signal_features.get(col))
            for col in augmented_cols
        ]])
        x_new_aug_norm = (x_new_aug - mean_a) / std_a
        _, prob_aug = predict_logistic(x_new_aug_norm, weights_a)

        result["augmented_probability_up"] = round(float(prob_aug[0]), 4)
        result["augmented_prediction"] = "up" if prob_aug[0] >= 0.5 else "down"
        result["prediction_delta"] = round(float(prob_aug[0] - prob_base[0]), 4)
    else:
        result["degraded_mode"] = True
        result["reason"] = "alternative_features_unavailable"

    return result
