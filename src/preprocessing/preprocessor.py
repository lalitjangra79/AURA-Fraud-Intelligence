"""Train-fitted preprocessing: log1p plus a standard scale for ``Amount``.

The fitted object holds only two numbers learned from data — the mean and the standard deviation
of ``log1p(Amount)`` — and both are computed from the **training window only**. Validation and
test frames are transformed with those frozen numbers, so no test statistic can influence a
training feature. ``V1..V28`` are passed through unchanged: the publisher already centred and
scaled them, and refitting them would break the documented source semantics.

No imputer is fitted because the validated dataset has no missing values; missing input is an
error rather than something to fill in. No resampler is applied: imbalance is a Phase 6 decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.features.build import (
    assemble_features,
    log1p_amount,
    validate_feature_inputs,
)
from src.features.spec import FeatureSpec


class PreprocessingError(ValueError):
    """Raised when preprocessing state is invalid or cannot be fitted."""


@dataclass(frozen=True)
class AmountScaler:
    """Standard-scaling state learned from the training window.

    Attributes:
        mean: Mean of ``log1p(Amount)`` on the training rows.
        std: Population standard deviation of ``log1p(Amount)`` on the training rows.
        observations: Number of training rows the statistics were computed from.
    """

    mean: float
    std: float
    observations: int

    def validate(self) -> None:
        """Check that the state is usable.

        Raises:
            PreprocessingError: If the mean is non-finite, the scale is non-positive, or no
                training observations are recorded.
        """
        if not np.isfinite(self.mean):
            raise PreprocessingError(f"amount mean must be finite, found {self.mean!r}")
        # Floating-point cancellation means a constant column can report a standard deviation
        # around 1e-16 instead of exactly zero. A scale that small is numerical noise: using it
        # would amplify rounding error into features, so it is rejected.
        scale_tolerance = float(np.sqrt(np.finfo(np.float64).eps)) * max(1.0, abs(self.mean))
        if not np.isfinite(self.std) or self.std <= scale_tolerance:
            raise PreprocessingError(
                f"amount standard deviation must be positive and finite, found {self.std!r} "
                f"(minimum usable scale is {scale_tolerance:.3e}). "
                "A constant training amount cannot be scaled."
            )
        if self.observations < 1:
            raise PreprocessingError("amount scaler needs at least one training observation")

    def transform(self, log_values: np.ndarray) -> np.ndarray:
        """Standardise already-logged values using the frozen training statistics."""
        return (np.asarray(log_values, dtype=float) - self.mean) / self.std

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-serialisable representation."""
        return {"mean": self.mean, "std": self.std, "observations": self.observations}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AmountScaler:
        """Rebuild a scaler from its serialised form and validate it."""
        try:
            scaler = cls(
                mean=float(payload["mean"]),
                std=float(payload["std"]),
                observations=int(payload["observations"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PreprocessingError(f"invalid amount scaler payload: {exc}") from exc
        scaler.validate()
        return scaler


@dataclass(frozen=True)
class FittedPreprocessor:
    """Frozen transformation state: the feature spec plus the training-window scaler.

    Attributes:
        spec: Feature allowlist applied by :meth:`transform`.
        amount_scaler: Training-fitted amount statistics.
        fitted_rows: Row count of the training frame the state was fitted on.
        fitted_time_max: Latest ``Time`` in the training frame, recorded so the fitted boundary
            can be audited later.
    """

    spec: FeatureSpec
    amount_scaler: AmountScaler
    fitted_rows: int
    fitted_time_max: float

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the frozen transformation to any partition, without refitting.

        Args:
            frame: Rows to transform, in any order. The frame's index is preserved.

        Returns:
            A feature frame with exactly ``spec.feature_names`` columns.

        Raises:
            FeatureBuildError: If the input violates the documented domain.
        """
        return assemble_features(
            frame,
            self.spec,
            amount_mean=self.amount_scaler.mean,
            amount_std=self.amount_scaler.std,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation for the model bundle."""
        return {
            "spec": self.spec.as_dict(),
            "amount_scaler": self.amount_scaler.as_dict(),
            "fitted_rows": self.fitted_rows,
            "fitted_time_max_seconds": self.fitted_time_max,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FittedPreprocessor:
        """Rebuild a fitted preprocessor from its serialised form."""
        if not isinstance(payload, dict):
            raise PreprocessingError("fitted preprocessor payload must be a mapping")
        try:
            spec = FeatureSpec.from_dict(payload["spec"])
            scaler = AmountScaler.from_dict(payload["amount_scaler"])
        except KeyError as exc:
            raise PreprocessingError(f"fitted preprocessor is missing key {exc}") from exc
        fitted_rows = int(payload.get("fitted_rows", 0))
        if fitted_rows < 1:
            raise PreprocessingError("fitted_rows must be at least 1")
        return cls(
            spec=spec,
            amount_scaler=scaler,
            fitted_rows=fitted_rows,
            fitted_time_max=float(payload.get("fitted_time_max_seconds", float("nan"))),
        )


def fit_preprocessor(train_frame: pd.DataFrame, spec: FeatureSpec) -> FittedPreprocessor:
    """Fit preprocessing on the training window only.

    Args:
        train_frame: Training partition. Nothing else may be passed in.
        spec: Feature specification.

    Returns:
        A frozen :class:`FittedPreprocessor`.

    Raises:
        FeatureBuildError: If the training frame violates the input domain.
        PreprocessingError: If the training amount is constant (zero scale).
    """
    validate_feature_inputs(train_frame, spec)
    if train_frame.empty:
        raise PreprocessingError("cannot fit preprocessing on an empty training frame")

    log_values = log1p_amount(train_frame[spec.amount.source], column=spec.amount.source)
    scaler = AmountScaler(
        mean=float(np.mean(log_values)),
        std=float(np.std(log_values, ddof=0)),
        observations=int(log_values.size),
    )
    scaler.validate()
    return FittedPreprocessor(
        spec=spec,
        amount_scaler=scaler,
        fitted_rows=int(len(train_frame)),
        fitted_time_max=float(train_frame[spec.time_column].max()),
    )


def transform_frame(frame: pd.DataFrame, preprocessor: FittedPreprocessor) -> pd.DataFrame:
    """Transform ``frame`` with a frozen preprocessor, never refitting it.

    Args:
        frame: Rows to transform.
        preprocessor: State fitted on the training window.

    Returns:
        The feature frame.
    """
    return preprocessor.transform(frame)
