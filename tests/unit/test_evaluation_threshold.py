"""Tests for threshold selection helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import MetricError
from src.evaluation.threshold import (
    ThresholdCosts,
    ThresholdError,
    compare_thresholds,
    cost_sensitive_threshold,
    evaluate_thresholds,
    f1_optimal_threshold,
    load_threshold_costs,
    precision_recall_curve_points,
    threshold_grid,
    validate_threshold,
)


def test_validate_threshold_rejects_invalid() -> None:
    with pytest.raises(ThresholdError):
        validate_threshold(1.5)
    with pytest.raises(ThresholdError):
        validate_threshold(float("nan"))


def test_threshold_costs_validate() -> None:
    costs = ThresholdCosts(false_negative=0.0, false_positive=1.0)
    with pytest.raises(ThresholdError):
        costs.validate()


def test_evaluate_thresholds_and_compare() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8])
    evaluations = evaluate_thresholds(y_true, y_score, [0.2, 0.5, 0.5])
    assert len(evaluations) == 2
    comparison = compare_thresholds(y_true, y_score, costs=ThresholdCosts(2.0, 1.0))
    assert "fixed_0.5" in comparison
    assert "f1_optimal" in comparison
    assert "cost_sensitive" in comparison


def test_f1_and_cost_thresholds() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    f1 = f1_optimal_threshold(y_true, y_score)
    assert 0.0 <= f1.threshold <= 1.0
    cost = cost_sensitive_threshold(y_true, y_score, ThresholdCosts(5.0, 1.0))
    assert 0.0 <= cost.threshold <= 1.0


def test_precision_recall_curve_requires_both_classes() -> None:
    with pytest.raises(MetricError):
        precision_recall_curve_points([0, 0, 0], [0.1, 0.2, 0.3])


def test_load_threshold_costs(tmp_path) -> None:
    path = tmp_path / "thresholds.yaml"
    path.write_text("costs:\n  false_negative: 5.0\n  false_positive: 2.0\n", encoding="utf-8")
    costs = load_threshold_costs(path)
    assert costs.false_negative == 5.0
    assert costs.false_positive == 2.0
    with pytest.raises(ThresholdError):
        load_threshold_costs(tmp_path / "missing.yaml")


def test_threshold_grid_contains_half() -> None:
    grid = threshold_grid([0, 1], [0.2, 0.8])
    assert 0.5 in grid
