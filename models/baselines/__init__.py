"""Small classifiers used by the live direction model and legacy benchmark."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BaselinePrediction:
    model_name: str
    predicted_direction: str
    probability_up: float
    n_training_samples: int


def train_historical_mean(y_train: np.ndarray) -> float:
    """Return the training frequency of up sessions."""
    return float(np.mean(y_train))


def predict_historical_mean(p_up: float) -> BaselinePrediction:
    """Predict using historical mean."""
    return BaselinePrediction(
        model_name="historical_mean",
        predicted_direction="up" if p_up >= 0.5 else "down",
        probability_up=p_up,
        n_training_samples=0,
    )


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.01,
    n_iter: int = 300,
    l2_lambda: float = 0.01,
) -> np.ndarray:
    """Logistic regression via gradient descent with L2 regularization.

    No sklearn dependency. Returns weight vector (bias in last position).
    """
    n_features = X_train.shape[1]
    X = np.column_stack([X_train, np.ones(X_train.shape[0])])
    weights = np.zeros(n_features + 1)

    for _ in range(n_iter):
        logits = np.clip(X @ weights, -10, 10)
        probs = 1.0 / (1.0 + np.exp(-logits))
        gradient = X.T @ (probs - y_train) / len(y_train)
        # Keep the intercept out of the penalty.
        gradient[:-1] += l2_lambda * weights[:-1] / len(y_train)
        weights -= lr * gradient

    return weights


def predict_logistic_regression(
    X: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict with logistic regression. Returns (predictions, probabilities)."""
    X_bias = np.column_stack([X, np.ones(X.shape[0])])
    logits = np.clip(X_bias @ weights, -10, 10)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(float)
    return preds, probs


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_depth: int = 3,
    min_samples_leaf: int = 10,
) -> dict:
    """Simple decision tree classifier (binary splits on single features).

    Lightweight implementation without sklearn. Uses recursive binary splitting.
    Returns tree as nested dict structure.
    """
    return _build_tree(X_train, y_train, depth=0, max_depth=max_depth,
                       min_samples_leaf=min_samples_leaf)


def _build_tree(
    X: np.ndarray,
    y: np.ndarray,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
) -> dict:
    """Recursively build a binary decision tree."""
    n_samples = len(y)
    p_up = float(np.mean(y)) if n_samples > 0 else 0.5

    if depth >= max_depth or n_samples < 2 * min_samples_leaf or len(np.unique(y)) <= 1:
        return {"leaf": True, "p_up": p_up, "n_samples": n_samples}

    best_gain = -np.inf
    best_feature = 0
    best_threshold = 0.0

    parent_impurity = _gini(y)

    for feature_idx in range(X.shape[1]):
        values = X[:, feature_idx]
        # Three candidate cuts keep this teaching-size tree cheap to fit.
        thresholds = np.percentile(values, [25, 50, 75])
        for threshold in thresholds:
            left_mask = values <= threshold
            right_mask = ~left_mask

            if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
                continue

            left_impurity = _gini(y[left_mask])
            right_impurity = _gini(y[right_mask])
            weighted_impurity = (
                left_mask.sum() / n_samples * left_impurity +
                right_mask.sum() / n_samples * right_impurity
            )
            gain = parent_impurity - weighted_impurity

            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
                best_threshold = threshold

    if best_gain <= 0:
        return {"leaf": True, "p_up": p_up, "n_samples": n_samples}

    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask

    return {
        "leaf": False,
        "feature": best_feature,
        "threshold": float(best_threshold),
        "left": _build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_leaf),
        "right": _build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_leaf),
        "p_up": p_up,
        "n_samples": n_samples,
    }


def _gini(y: np.ndarray) -> float:
    """Gini impurity."""
    if len(y) == 0:
        return 0.0
    p = np.mean(y)
    return 2 * p * (1 - p)


def predict_decision_tree(
    X: np.ndarray,
    tree: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict with decision tree. Returns (predictions, probabilities)."""
    probs = np.array([_traverse_tree(x, tree) for x in X])
    preds = (probs >= 0.5).astype(float)
    return preds, probs


def _traverse_tree(x: np.ndarray, node: dict) -> float:
    """Traverse tree to get probability for one sample."""
    if node["leaf"]:
        return node["p_up"]
    if x[node["feature"]] <= node["threshold"]:
        return _traverse_tree(x, node["left"])
    return _traverse_tree(x, node["right"])


def normalize_features(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-score normalization. Returns (X_train_norm, X_test_norm)."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std
