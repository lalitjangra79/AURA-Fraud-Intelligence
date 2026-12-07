"""Pure feature transforms and input-domain checks.

Every function here is stateless: it computes a column from the row's own values only, so a row's
features cannot depend on any other row (past or future). The train-fitted scaling state lives in
:mod:`src.preprocessing.preprocessor`.

``Amount`` is log-transformed only after its domain is verified (finite and non-negative), because
``log1p`` of a negative amount is undefined and a refund/corruption signal must be surfaced, not
silently transformed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import FeatureSpec

#: Columns that may never appear in a feature matrix, with the reason.
FORBIDDEN_FEATURE_COLUMNS: tuple[str, ...] = ("Class", "Time", "Amount")


class FeatureBuildError(ValueError):
    """Raised when a frame cannot be turned into leakage-safe features."""


def validate_feature_inputs(frame: pd.DataFrame, spec: FeatureSpec) -> None:
    """Validate the columns and domains the feature transforms depend on.

    Args:
        frame: Raw or partition frame containing ``Time``, ``Amount`` and the passthrough
            columns. The target column is validated when present.
        spec: Feature specification being applied.

    Raises:
        FeatureBuildError: If a required column is missing, a value is missing or non-finite,
            ``Amount`` is negative, ``Time`` is negative, or the label is not binary.
    """
    if frame.empty:
        raise FeatureBuildError("cannot build features from an empty frame")

    required = (spec.time_column, spec.amount.source, *spec.passthrough)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise FeatureBuildError(f"frame is missing required column(s): {missing}")

    for column in required:
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series):
            raise FeatureBuildError(f"{column} must be numeric, found dtype {series.dtype}")
        if series.isna().any():
            raise FeatureBuildError(
                f"{column} contains {int(series.isna().sum())} missing value(s); "
                "missing values are never imputed silently"
            )
        if not np.all(np.isfinite(series.to_numpy(dtype=float))):
            raise FeatureBuildError(f"{column} contains non-finite values")

    amount = frame[spec.amount.source].to_numpy(dtype=float)
    if (amount < 0.0).any():
        offending = int((amount < 0.0).sum())
        raise FeatureBuildError(
            f"{spec.amount.source} has {offending} negative value(s); log1p requires a "
            "non-negative domain. Refunds and corrupted values must be resolved before "
            "feature building, not silently transformed."
        )

    if (frame[spec.time_column].to_numpy(dtype=float) < 0.0).any():
        raise FeatureBuildError(f"{spec.time_column} must be non-negative elapsed seconds")

    if spec.target in frame.columns:
        labels = frame[spec.target]
        if labels.isna().any():
            raise FeatureBuildError(f"{spec.target} contains missing values")
        invalid = sorted(set(labels.unique()) - {0, 1})
        if invalid:
            raise FeatureBuildError(f"{spec.target} must be binary {{0, 1}}, found {invalid}")


def log1p_amount(amounts: pd.Series | np.ndarray, *, column: str = "Amount") -> np.ndarray:
    """Return ``log1p`` of a non-negative amount array.

    Args:
        amounts: Raw amounts.
        column: Column name used in error messages.

    Returns:
        Float array of ``log(1 + amount)``.

    Raises:
        FeatureBuildError: If any value is negative, missing or non-finite.
    """
    values = np.asarray(amounts, dtype=float)
    if values.size and not np.all(np.isfinite(values)):
        raise FeatureBuildError(f"{column} contains non-finite values; log1p is undefined")
    if values.size and (values < 0.0).any():
        raise FeatureBuildError(f"{column} contains negative values; log1p is undefined")
    return np.log1p(values)


def hour_of_day(times: pd.Series | np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Return the clock hour implied by elapsed seconds, as a float in ``[0, 24)``.

    ``Time`` is seconds elapsed since the first record, not a wall clock, so the result is
    "hour within the capture window", not local time.
    """
    values = np.asarray(times, dtype=float)
    hours = np.floor(values / spec.time.seconds_per_hour) % spec.time.hours_per_day
    return hours


def assemble_features(
    frame: pd.DataFrame,
    spec: FeatureSpec,
    *,
    amount_mean: float,
    amount_std: float,
) -> pd.DataFrame:
    """Build the allowlisted feature frame with an already-fitted scaling state.

    Args:
        frame: Frame containing ``Time``, ``Amount`` and the passthrough columns.
        spec: Feature specification.
        amount_mean: Mean of ``log1p(Amount)`` measured on the training window.
        amount_std: Population standard deviation of ``log1p(Amount)`` on the training window.

    Returns:
        A frame indexed like ``frame`` with exactly ``spec.feature_names`` as columns. The
        target, ``Time`` and raw ``Amount`` are not included.

    Raises:
        FeatureBuildError: If the input fails validation or the scaler is degenerate.
    """
    validate_feature_inputs(frame, spec)
    if not np.isfinite(amount_std) or amount_std <= 0.0:
        raise FeatureBuildError(
            f"fitted amount scale must be positive and finite, found {amount_std!r}"
        )

    log_values = log1p_amount(frame[spec.amount.source], column=spec.amount.source)

    features = pd.DataFrame(index=frame.index)
    for column in spec.passthrough:
        features[column] = frame[column].to_numpy(dtype=float)
    features[spec.amount.log1p_column] = log_values
    features[spec.amount.scaled_column] = (log_values - amount_mean) / amount_std
    features[spec.time.hour_of_day_column] = hour_of_day(frame[spec.time_column], spec)

    ordered = features.loc[:, list(spec.feature_names)]
    spec.validate_feature_frame(ordered)
    return ordered


def assert_no_forbidden_columns(features: pd.DataFrame) -> None:
    """Raise if a forbidden column (target, raw time or raw amount) reached a feature frame.

    Args:
        features: Candidate feature frame.

    Raises:
        FeatureBuildError: If any forbidden column is present.
    """
    present = sorted(set(map(str, features.columns)) & set(FORBIDDEN_FEATURE_COLUMNS))
    if present:
        raise FeatureBuildError(f"feature frame contains forbidden column(s): {present}")
