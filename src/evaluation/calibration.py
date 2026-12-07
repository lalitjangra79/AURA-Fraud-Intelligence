"""Probability calibration assessment and optional isotonic calibration.

Calibration is assessed on the partition supplied by the caller. Fitting a calibrator on
validation or test predictions would leak those labels into the model, so the training
pipeline fits calibrators on training predictions only and evaluates them on validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


class CalibrationError(ValueError):
    """Raised when calibration inputs are invalid."""


@dataclass(frozen=True)
class CalibrationResult:
    """Calibration metrics before and after an optional calibrator."""

    brier_before: float
    brier_after: float | None
    applied: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "brier_before": self.brier_before,
            "brier_after": self.brier_after,
            "applied": self.applied,
            "reason": self.reason,
        }


def _validate_pairs(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise CalibrationError("labels and probabilities must have the same non-empty shape")
    if not np.all(np.isfinite(y_prob)) or np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise CalibrationError("probabilities must be finite values in [0, 1]")
    invalid = sorted(set(np.unique(y_true).tolist()) - {0, 1})
    if invalid:
        raise CalibrationError(f"labels must be binary {{0, 1}}, found {invalid}")


def brier_score(y_true: np.ndarray | list[int], y_prob: np.ndarray | list[float]) -> float:
    """Compute the Brier score (lower is better)."""
    labels = np.asarray(y_true).astype(float)
    probabilities = np.asarray(y_prob, dtype=float)
    _validate_pairs(labels.astype(int), probabilities)
    return float(np.mean((probabilities - labels) ** 2))


def reliability_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute a reliability (calibration) curve.

    Returns bin centres, empirical positive rates, and counts.
    """
    labels = np.asarray(y_true).astype(int)
    probabilities = np.asarray(y_prob, dtype=float)
    _validate_pairs(labels, probabilities)
    if n_bins < 2:
        raise CalibrationError("n_bins must be at least 2")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres: list[float] = []
    empirical: list[float] = []
    counts: list[int] = []
    for lower, upper in zip(edges[:-1], edges[1:], strict=False):
        if upper == 1.0:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        count = int(mask.sum())
        centres.append(float((lower + upper) / 2.0))
        if count == 0:
            empirical.append(float("nan"))
            counts.append(0)
            continue
        empirical.append(float(labels[mask].mean()))
        counts.append(count)
    return {
        "bin_centres": centres,
        "empirical_positive_rate": empirical,
        "counts": counts,
        "n_bins": n_bins,
    }


def fit_isotonic_calibrator(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
) -> IsotonicRegression:
    """Fit an isotonic calibrator on the supplied (training) predictions.

    The caller is responsible for supplying training data only; this function does not know
    which partition it receives.
    """
    labels = np.asarray(y_true).astype(float)
    probabilities = np.asarray(y_prob, dtype=float)
    _validate_pairs(labels.astype(int), probabilities)
    if len(np.unique(labels)) < 2:
        raise CalibrationError("isotonic calibration requires both classes")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(probabilities, labels)
    return calibrator


def apply_calibrator(
    calibrator: IsotonicRegression,
    y_prob: np.ndarray | list[float],
) -> np.ndarray:
    """Apply a fitted calibrator to probabilities."""
    probabilities = np.asarray(y_prob, dtype=float)
    if probabilities.size == 0:
        raise CalibrationError("cannot calibrate an empty array")
    if not np.all(np.isfinite(probabilities)) or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise CalibrationError("probabilities must be finite values in [0, 1]")
    calibrated = np.asarray(calibrator.predict(probabilities), dtype=float)
    return np.clip(calibrated, 0.0, 1.0)


def assess_calibration(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    *,
    calibrator: IsotonicRegression | None = None,
    min_brier_improvement: float = 0.0,
) -> CalibrationResult:
    """Assess calibration and optionally compare a fitted calibrator.

    The calibrator must already be fitted on training data by the caller.
    """
    labels = np.asarray(y_true).astype(int)
    probabilities = np.asarray(y_prob, dtype=float)
    _validate_pairs(labels, probabilities)
    before = brier_score(labels, probabilities)
    if calibrator is None:
        return CalibrationResult(
            brier_before=before,
            brier_after=None,
            applied=False,
            reason="No calibrator supplied; reporting uncalibrated probabilities.",
        )
    calibrated = apply_calibrator(calibrator, probabilities)
    after = brier_score(labels, calibrated)
    applied = after <= before - min_brier_improvement
    reason = (
        "Calibrator reduces validation Brier score; calibrated probabilities are used."
        if applied
        else "Calibrator does not improve validation Brier score; uncalibrated probabilities are retained."
    )
    return CalibrationResult(
        brier_before=before,
        brier_after=after,
        applied=applied,
        reason=reason,
    )
