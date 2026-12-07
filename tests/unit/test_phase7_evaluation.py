"""Tests for Phase 7 evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest
from scripts import evaluate_test

from src.evaluation.metrics import evaluate_predictions


def test_wilson_ci_bounds() -> None:
    interval = evaluate_test._wilson_ci(57, 75)
    assert interval is not None
    assert 0.0 <= interval[0] <= interval[1] <= 1.0
    assert evaluate_test._wilson_ci(0, 0) is None


def test_bootstrap_intervals_runs() -> None:
    rng = np.random.default_rng(1)
    y = np.array([0] * 95 + [1] * 5)
    scores = rng.random(len(y))
    result = evaluate_test._bootstrap_intervals(y, scores, 0.5, n_replicates=20, seed=1)
    assert result["replicates_used"] > 0
    assert "average_precision_ci_95" in result


def test_verify_test_partition_rejects_mismatch() -> None:
    import pandas as pd

    frame = pd.DataFrame({"Class": [0] * 10, "Time": [1.0] * 10})
    with pytest.raises(ValueError):
        evaluate_test._verify_test_partition(frame)


def test_metric_calculations() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = evaluate_predictions(y, scores, threshold=0.5)
    assert metrics.confusion.true_positives == 2
    assert metrics.confusion.false_positives == 0
    assert metrics.average_precision is not None
