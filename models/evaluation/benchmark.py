"""Model evaluation protocol — rolling time splits, no shuffles, baseline vs augmented.

Section 17:
- Rolling time splits
- No random shuffles
- Baseline vs augmented comparison

Metrics: AUC, F1, Brier score, stability across windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from models.baselines import (
    normalize_features,
    train_historical_mean,
    train_logistic_regression,
    predict_logistic_regression,
    train_decision_tree,
    predict_decision_tree,
)
from models.augmented import (
    train_augmented_logistic,
    train_augmented_tree,
)


@dataclass
class ModelMetrics:
    """Evaluation metrics for one model on one split."""
    auc: float | None = None
    f1: float | None = None
    balanced_accuracy: float | None = None
    brier_score: float | None = None
    n_samples: int = 0


@dataclass
class EvaluationResult:
    """Full evaluation result: baseline vs augmented comparison."""
    ticker: str = ""
    # Baseline metrics (averaged across splits)
    baseline_logistic: ModelMetrics = field(default_factory=ModelMetrics)
    baseline_tree: ModelMetrics = field(default_factory=ModelMetrics)
    baseline_mean: ModelMetrics = field(default_factory=ModelMetrics)
    # Augmented metrics
    augmented_logistic: ModelMetrics = field(default_factory=ModelMetrics)
    augmented_tree: ModelMetrics = field(default_factory=ModelMetrics)
    # Deltas (augmented - baseline)
    delta_auc_logistic: float | None = None
    delta_auc_tree: float | None = None
    delta_f1_logistic: float | None = None
    # Stability
    auc_std_baseline: float | None = None
    auc_std_augmented: float | None = None
    # Meta
    n_splits: int = 0
    n_total_samples: int = 0
    degraded: bool = False
    degraded_reason: str = ""


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> ModelMetrics:
    """Compute classification metrics. Numpy-only, no sklearn."""
    n = len(y_true)
    if n == 0:
        return ModelMetrics()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    # Balanced accuracy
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

    # AUC from average ranks, including ties and the curve endpoints.
    auc = None
    if y_prob is not None and len(np.unique(y_true)) == 2:
        order = np.argsort(y_prob)
        scores = y_prob[order]
        ranks = np.arange(1, n + 1, dtype=float)
        start = 0
        while start < n:
            end = start + 1
            while end < n and scores[end] == scores[start]:
                end += 1
            ranks[start:end] = np.mean(ranks[start:end])
            start = end
        original_ranks = np.empty(n, dtype=float)
        original_ranks[order] = ranks
        n_pos = int(np.sum(y_true == 1))
        n_neg = n - n_pos
        auc = float((np.sum(original_ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    return ModelMetrics(
        auc=round(auc, 4) if auc is not None else None,
        f1=round(f1, 4),
        balanced_accuracy=round(balanced_acc, 4),
        brier_score=round(brier, 4) if brier is not None else None,
        n_samples=n,
    )


def evaluate_models(
    X_market: np.ndarray,
    X_augmented: np.ndarray,
    y: np.ndarray,
    ticker: str = "",
    n_splits: int = 5,
    min_train_size: int = 60,
) -> EvaluationResult:
    """Run full evaluation: baselines vs augmented with rolling time splits.

    Uses expanding window. No shuffling. Temporal ordering preserved.
    """
    result = EvaluationResult(ticker=ticker, n_total_samples=len(y))
    n_total = len(y)

    if n_splits < 1 or min_train_size < 1:
        raise ValueError("n_splits and min_train_size must be positive")
    if X_market.ndim != 2 or X_augmented.ndim != 2 or X_market.shape[0] != n_total or X_augmented.shape[0] != n_total:
        raise ValueError("market, augmented, and target rows must align")
    if not np.all(np.isfinite(X_market)) or not np.all(np.isfinite(X_augmented)) or not np.all(np.isfinite(y)):
        raise ValueError("model inputs must be finite")

    if n_total < min_train_size + 20:
        result.degraded = True
        result.degraded_reason = "insufficient_samples"
        return result

    split_size = max((n_total - min_train_size) // n_splits, 10)

    baseline_log_metrics = []
    baseline_tree_metrics = []
    baseline_mean_metrics = []
    augmented_log_metrics = []
    augmented_tree_metrics = []

    for split_idx in range(n_splits):
        test_end = n_total - split_idx * split_size
        test_start = test_end - split_size
        if test_start < min_train_size:
            break

        X_mkt_train = X_market[:test_start]
        X_mkt_test = X_market[test_start:test_end]
        X_aug_train = X_augmented[:test_start]
        X_aug_test = X_augmented[test_start:test_end]
        y_train = y[:test_start]
        y_test = y[test_start:test_end]

        if len(y_test) < 5 or len(np.unique(y_train)) < 2:
            continue

        p_mean = train_historical_mean(y_train)
        probs_mean = np.full(len(y_test), p_mean)
        preds_mean = (probs_mean >= 0.5).astype(float)
        baseline_mean_metrics.append(compute_metrics(y_test, preds_mean, probs_mean))

        # Normalize
        X_mkt_train_n, X_mkt_test_n = normalize_features(X_mkt_train, X_mkt_test)
        X_aug_train_n, X_aug_test_n = normalize_features(X_aug_train, X_aug_test)

        # Baseline logistic
        w_base = train_logistic_regression(X_mkt_train_n, y_train)
        preds_b, probs_b = predict_logistic_regression(X_mkt_test_n, w_base)
        baseline_log_metrics.append(compute_metrics(y_test, preds_b, probs_b))

        # Baseline tree
        tree_base = train_decision_tree(X_mkt_train_n, y_train)
        preds_bt, probs_bt = predict_decision_tree(X_mkt_test_n, tree_base)
        baseline_tree_metrics.append(compute_metrics(y_test, preds_bt, probs_bt))

        # Augmented logistic
        w_aug = train_augmented_logistic(X_aug_train_n, y_train)
        preds_a, probs_a = predict_logistic_regression(X_aug_test_n, w_aug)
        augmented_log_metrics.append(compute_metrics(y_test, preds_a, probs_a))

        # Augmented tree
        tree_aug = train_augmented_tree(X_aug_train_n, y_train)
        preds_at, probs_at = predict_decision_tree(X_aug_test_n, tree_aug)
        augmented_tree_metrics.append(compute_metrics(y_test, preds_at, probs_at))

    if not baseline_log_metrics:
        result.degraded = True
        result.degraded_reason = "no_valid_splits"
        return result

    result.n_splits = len(baseline_log_metrics)
    result.baseline_logistic = _average_metrics(baseline_log_metrics)
    result.baseline_tree = _average_metrics(baseline_tree_metrics)
    result.augmented_logistic = _average_metrics(augmented_log_metrics)
    result.augmented_tree = _average_metrics(augmented_tree_metrics)

    result.baseline_mean = _average_metrics(baseline_mean_metrics)

    # Deltas
    if result.baseline_logistic.auc is not None and result.augmented_logistic.auc is not None:
        result.delta_auc_logistic = round(result.augmented_logistic.auc - result.baseline_logistic.auc, 4)
    if result.baseline_tree.auc is not None and result.augmented_tree.auc is not None:
        result.delta_auc_tree = round(result.augmented_tree.auc - result.baseline_tree.auc, 4)
    if result.baseline_logistic.f1 is not None and result.augmented_logistic.f1 is not None:
        result.delta_f1_logistic = round(result.augmented_logistic.f1 - result.baseline_logistic.f1, 4)

    # Stability (std of AUC across splits)
    base_aucs = [m.auc for m in baseline_log_metrics if m.auc is not None]
    aug_aucs = [m.auc for m in augmented_log_metrics if m.auc is not None]
    if base_aucs:
        result.auc_std_baseline = round(float(np.std(base_aucs)), 4)
    if aug_aucs:
        result.auc_std_augmented = round(float(np.std(aug_aucs)), 4)

    return result


def _average_metrics(metrics_list: list[ModelMetrics]) -> ModelMetrics:
    """Average metrics across splits."""
    if not metrics_list:
        return ModelMetrics()

    def _avg(attr: str) -> float | None:
        vals = [getattr(m, attr) for m in metrics_list if getattr(m, attr) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return ModelMetrics(
        auc=_avg("auc"),
        f1=_avg("f1"),
        balanced_accuracy=_avg("balanced_accuracy"),
        brier_score=_avg("brier_score"),
        n_samples=sum(m.n_samples for m in metrics_list),
    )
