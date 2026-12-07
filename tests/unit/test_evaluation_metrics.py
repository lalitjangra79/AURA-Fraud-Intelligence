"""Tests for the Phase 5 evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    MetricError,
    evaluate_predictions,
    rank_by_average_precision,
    validate_scores,
)


@pytest.mark.unit
def test_perfect_predictions_score_one() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    result = evaluate_predictions(y, scores, threshold=0.5)
    assert result.average_precision == 1.0
    assert result.roc_auc == 1.0
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    assert result.confusion.true_positives == 2
    assert result.confusion.false_positives == 0
    assert result.confusion.false_negatives == 0
    assert result.threshold == 0.5
    assert result.undefined_metrics == ()


@pytest.mark.unit
def test_threshold_is_recorded_explicitly() -> None:
    y = np.array([0, 1])
    scores = np.array([0.4, 0.6])
    result = evaluate_predictions(y, scores, threshold=0.7)
    assert result.threshold == 0.7
    assert result.confusion.true_positives == 0
    assert result.confusion.false_negatives == 1
    assert "precision" in result.undefined_metrics


@pytest.mark.unit
def test_zero_division_precision_is_flagged() -> None:
    y = np.array([0, 0, 1])
    scores = np.array([0.1, 0.2, 0.3])
    result = evaluate_predictions(y, scores, threshold=0.5)
    assert result.precision == 0.0
    assert "precision" in result.undefined_metrics
    assert result.recall == 0.0
    assert result.f1 == 0.0


@pytest.mark.unit
def test_single_class_sets_ranking_metrics_to_none() -> None:
    y = np.array([0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3])
    result = evaluate_predictions(y, scores)
    assert result.average_precision is None
    assert result.roc_auc is None
    assert "average_precision" in result.undefined_metrics
    assert "roc_auc" in result.undefined_metrics
    assert result.recall is None
    assert "recall" in result.undefined_metrics


@pytest.mark.unit
def test_single_positive_class_sets_ranking_metrics_to_none() -> None:
    y = np.array([1, 1, 1])
    scores = np.array([0.7, 0.8, 0.9])
    result = evaluate_predictions(y, scores)
    assert result.average_precision is None
    assert result.roc_auc is None


@pytest.mark.unit
def test_validate_scores_rejects_bad_inputs() -> None:
    with pytest.raises(MetricError):
        validate_scores(np.array([0, 1]), np.array([0.5]), 0.5)
    with pytest.raises(MetricError):
        validate_scores(np.array([]), np.array([]), 0.5)
    with pytest.raises(MetricError):
        validate_scores(np.array([0, 2]), np.array([0.5, 0.6]), 0.5)
    with pytest.raises(MetricError):
        validate_scores(np.array([0, 1]), np.array([0.5, 1.5]), 0.5)
    with pytest.raises(MetricError):
        validate_scores(np.array([0, 1]), np.array([0.5, np.nan]), 0.5)
    with pytest.raises(MetricError):
        validate_scores(np.array([0, 1]), np.array([0.5, 0.6]), 1.5)


@pytest.mark.unit
def test_rank_by_average_precision_puts_undefined_last() -> None:

    defined = evaluate_predictions(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    undefined = evaluate_predictions(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    ranked = rank_by_average_precision({"a": defined, "b": undefined})
    assert [name for name, _ in ranked] == ["a", "b"]
    assert ranked[1][1] == -np.inf


@pytest.mark.unit
def test_default_threshold_constant() -> None:
    assert DEFAULT_THRESHOLD == 0.5
