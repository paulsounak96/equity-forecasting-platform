"""Tests for the model layer — baselines, augmented, evaluation, explainability."""
from __future__ import annotations

import numpy as np
import pytest

from models.baselines import (
    train_historical_mean,
    train_logistic_regression,
    predict_logistic_regression,
    train_decision_tree,
    predict_decision_tree,
    normalize_features,
)
from models.augmented import (
    train_augmented_logistic,
    build_augmented_features,
    predict_augmented,
)
from models.evaluation.benchmark import compute_metrics, evaluate_models, ModelMetrics
from models.explainability import explain_prediction, FeatureContribution


# ═══════════════════════════════════════════════════════════════════════════════
# Baseline Models Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestHistoricalMean:
    def test_returns_proportion(self):
        y = np.array([1, 1, 1, 0, 0])
        p = train_historical_mean(y)
        assert p == pytest.approx(0.6)

    def test_all_up(self):
        y = np.ones(20)
        assert train_historical_mean(y) == 1.0

    def test_all_down(self):
        y = np.zeros(20)
        assert train_historical_mean(y) == 0.0


class TestLogisticRegression:
    def test_trains_and_predicts(self):
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (100, 5))
        y = (X[:, 0] > 0).astype(float)  # Simple linear boundary

        w = train_logistic_regression(X, y, n_iter=500)
        preds, probs = predict_logistic_regression(X, w)
        accuracy = np.mean(preds == y)
        assert accuracy > 0.7  # Should learn the pattern

    def test_output_shapes(self):
        X = np.random.randn(50, 3)
        y = np.random.randint(0, 2, 50).astype(float)
        w = train_logistic_regression(X, y)
        preds, probs = predict_logistic_regression(X, w)
        assert preds.shape == (50,)
        assert probs.shape == (50,)
        assert np.all((probs >= 0) & (probs <= 1))


class TestDecisionTree:
    def test_trains_and_predicts(self):
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (200, 4))
        y = (X[:, 0] + X[:, 1] > 0).astype(float)

        tree = train_decision_tree(X, y, max_depth=4)
        preds, probs = predict_decision_tree(X, tree)
        accuracy = np.mean(preds == y)
        assert accuracy > 0.6

    def test_leaf_node_structure(self):
        X = np.array([[1], [2], [3], [4], [5]]).astype(float)
        y = np.array([0, 0, 1, 1, 1]).astype(float)
        tree = train_decision_tree(X, y, max_depth=1, min_samples_leaf=1)
        assert "leaf" in tree or "feature" in tree

    def test_probabilities_bounded(self):
        X = np.random.randn(100, 3)
        y = np.random.randint(0, 2, 100).astype(float)
        tree = train_decision_tree(X, y)
        _, probs = predict_decision_tree(X, tree)
        assert np.all((probs >= 0) & (probs <= 1))


class TestNormalization:
    def test_z_scores(self):
        X_train = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
        X_test = np.array([[3, 4]], dtype=float)
        X_train_n, X_test_n = normalize_features(X_train, X_test)
        assert X_train_n.mean(axis=0) == pytest.approx([0, 0], abs=0.01)
        assert X_test_n.shape == (1, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# Augmented Models Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAugmentedModels:
    def test_build_augmented_features(self):
        market = {"ret_1d_lag1": 0.01, "vol_20d": 0.015}
        alt = {"text_sentiment_mean": 0.3, "product_discount": None}
        arr, names, n_missing = build_augmented_features(market, alt)
        assert len(arr) == 4
        assert n_missing == 1  # product_discount is None

    def test_augmented_logistic_runs(self):
        X = np.random.randn(100, 8)
        y = np.random.randint(0, 2, 100).astype(float)
        w = train_augmented_logistic(X, y)
        assert w.shape[0] == 9  # 8 features + bias


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvaluation:
    def test_compute_metrics_basic(self):
        y_true = np.array([1, 1, 0, 0, 1])
        y_pred = np.array([1, 0, 0, 1, 1])
        y_prob = np.array([0.8, 0.4, 0.2, 0.6, 0.9])
        m = compute_metrics(y_true, y_pred, y_prob)
        assert m.auc is not None
        assert m.f1 is not None
        assert m.balanced_accuracy is not None
        assert m.brier_score is not None

    def test_perfect_predictions(self):
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = y_true.copy()
        y_prob = y_true.copy().astype(float)
        m = compute_metrics(y_true, y_pred, y_prob)
        assert m.f1 == 1.0
        assert m.balanced_accuracy == 1.0
        assert m.brier_score == 0.0

    def test_evaluate_models_runs(self):
        rng = np.random.default_rng(42)
        X_market = rng.normal(0, 1, (200, 5))
        X_aug = rng.normal(0, 1, (200, 8))
        y = (X_market[:, 0] > 0).astype(float)

        result = evaluate_models(X_market, X_aug, y, "TEST", n_splits=3)
        assert not result.degraded
        assert result.n_splits > 0
        assert result.baseline_logistic.auc is not None

    def test_evaluate_insufficient_data(self):
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20).astype(float)
        result = evaluate_models(X, X, y, "TEST")
        assert result.degraded
        assert result.degraded_reason == "insufficient_samples"


# ═══════════════════════════════════════════════════════════════════════════════
# Explainability Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestExplainability:
    def test_basic_explanation(self):
        expl = explain_prediction(
            ticker="AAPL",
            effective_date="2026-06-30",
            baseline_prob=0.55,
            augmented_prob=0.62,
            feature_values={"ret_1d_lag1": 0.01, "text_sentiment_mean": 0.3},
            coverage_score=0.8,
        )
        assert expl.baseline_direction == "up"
        assert expl.augmented_direction == "up"
        assert expl.prediction_delta == pytest.approx(0.07)
        assert "bullish" in expl.delta_interpretation.lower() or "toward bullish" in expl.delta_interpretation.lower()

    def test_degraded_explanation(self):
        expl = explain_prediction(
            ticker="AAPL",
            effective_date="2026-06-30",
            baseline_prob=0.45,
            augmented_prob=None,
            feature_values={"ret_1d_lag1": -0.02},
            coverage_score=0.3,
        )
        assert expl.degraded is True
        assert expl.augmented_direction is None
        assert expl.coverage_condition == "minimal"

    def test_contributors_sorted_by_magnitude(self):
        expl = explain_prediction(
            ticker="AAPL",
            effective_date="2026-06-30",
            baseline_prob=0.5,
            augmented_prob=0.6,
            feature_values={"ret_1d_lag1": 0.01, "text_sentiment_mean": 0.5, "vol_20d": -0.03},
            coverage_score=0.7,
        )
        if len(expl.top_contributors) >= 2:
            # Should be sorted by |contribution|
            contribs = [abs(c.contribution) for c in expl.top_contributors]
            assert contribs == sorted(contribs, reverse=True)
