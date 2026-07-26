"""Augmented models — market + alternative data features.

Section 16:
- market + text features
- market + vision features
- market + combined alt data

Augmented models must never hide baseline performance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models.baselines import (
    train_logistic_regression,
    predict_logistic_regression,
    train_decision_tree,
    predict_decision_tree,
    normalize_features,
)


@dataclass
class AugmentedPrediction:
    """Output from an augmented model."""
    model_name: str
    predicted_direction: str
    probability_up: float
    feature_set: str  # "market+text", "market+vision", "market+combined"
    n_features_used: int
    n_features_missing: int
    confidence: float


def train_augmented_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.005,
    n_iter: int = 400,
    l2_lambda: float = 0.05,
) -> np.ndarray:
    """Logistic regression for augmented feature set.

    Uses stronger regularization than baseline because alt data features
    are noisier and more likely to overfit.
    """
    return train_logistic_regression(X_train, y_train, lr, n_iter, l2_lambda)


def train_augmented_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_depth: int = 4,
    min_samples_leaf: int = 15,
) -> dict:
    """Decision tree for augmented feature set.

    Slightly deeper than baseline to capture interaction effects,
    but with larger min_leaf to prevent overfitting on noisy alt data.
    """
    return train_decision_tree(X_train, y_train, max_depth, min_samples_leaf)


def build_augmented_features(
    market_features: dict,
    alternative_features: dict,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str], int]:
    """Combine market and alternative features into one feature vector.

    Handles None values by replacing with 0.0 and counting missing.
    Returns (feature_array, feature_names, n_missing).
    """
    all_features = {}
    all_features.update(market_features)
    all_features.update(alternative_features)

    if feature_names is None:
        feature_names = sorted(all_features.keys())

    values = []
    n_missing = 0
    for name in feature_names:
        val = all_features.get(name)
        if val is None:
            values.append(0.0)
            n_missing += 1
        else:
            values.append(float(val))

    return np.array(values), feature_names, n_missing


def predict_augmented(
    X: np.ndarray,
    weights: np.ndarray,
    model_name: str,
    feature_set: str,
    n_features_missing: int,
) -> AugmentedPrediction:
    """Generate prediction from augmented logistic model."""
    preds, probs = predict_logistic_regression(X.reshape(1, -1), weights)
    p_up = float(probs[0])

    # Confidence decreases with missing features
    base_confidence = 0.7
    missing_penalty = n_features_missing * 0.05
    confidence = max(0.2, base_confidence - missing_penalty)

    return AugmentedPrediction(
        model_name=model_name,
        predicted_direction="up" if p_up >= 0.5 else "down",
        probability_up=p_up,
        feature_set=feature_set,
        n_features_used=X.shape[0] - n_features_missing,
        n_features_missing=n_features_missing,
        confidence=confidence,
    )
