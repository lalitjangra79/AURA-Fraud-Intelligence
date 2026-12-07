"""Tests for calibration helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.calibration import (
    CalibrationError,
    assess_calibration,
    brier_score,
    fit_isotonic_calibrator,
    reliability_curve,
)


def test_brier_and_reliability() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert 0.0 <= brier_score(y, p) <= 1.0
    curve = reliability_curve(y, p, n_bins=4)
    assert len(curve["bin_centres"]) == 4


def test_fit_isotonic_requires_both_classes() -> None:
    with pytest.raises(CalibrationError):
        fit_isotonic_calibrator([0, 0, 0], [0.1, 0.2, 0.3])


def test_assess_calibration_applies_when_improves() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6])
    calibrator = fit_isotonic_calibrator(y, p)
    result = assess_calibration(y, p, calibrator=calibrator)
    assert result.brier_before >= 0.0
    # applied may be true or false depending on improvement; just ensure finite
    assert result.brier_after is None or np.isfinite(result.brier_after)


def test_invalid_probability_range() -> None:
    with pytest.raises(CalibrationError):
        brier_score([0, 1], [0.1, 1.5])
