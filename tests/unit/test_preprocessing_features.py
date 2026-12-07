"""Leakage and correctness tests for feature building and train-fitted preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureBuildError, log1p_amount
from src.features.spec import default_feature_spec
from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN, TIME_COLUMN
from src.preprocessing.preprocessor import (
    FittedPreprocessor,
    PreprocessingError,
    fit_preprocessor,
)


@pytest.fixture
def spec():
    return default_feature_spec()


@pytest.mark.unit
def test_fit_uses_only_the_training_rows(make_transactions, spec) -> None:
    train = make_transactions(rows=50)
    validation = make_transactions(rows=30)

    fitted = fit_preprocessor(train, spec)
    expected_mean = float(np.mean(np.log1p(train[AMOUNT_COLUMN].to_numpy(dtype=float))))
    assert fitted.fitted_rows == len(train)
    assert fitted.amount_scaler.observations == len(train)
    assert fitted.amount_scaler.mean == pytest.approx(expected_mean)
    assert fitted.fitted_time_max == float(train[TIME_COLUMN].max())

    # Fitting on a larger, different population moves the statistics: the function uses
    # exactly the frame it is given, and only the training frame is ever given.
    larger = pd.concat(
        [train, validation.assign(**{AMOUNT_COLUMN: validation[AMOUNT_COLUMN] * 500})],
        ignore_index=True,
    )
    other = fit_preprocessor(larger, spec)
    assert other.amount_scaler.mean != pytest.approx(fitted.amount_scaler.mean)
    assert other.amount_scaler.observations == len(larger)


@pytest.mark.unit
def test_transform_emits_exactly_the_allowlisted_features(make_transactions, spec) -> None:
    train = make_transactions(rows=40)
    features = fit_preprocessor(train, spec).transform(train)

    assert tuple(features.columns) == spec.feature_names
    assert LABEL_COLUMN not in features.columns
    assert TIME_COLUMN not in features.columns
    assert AMOUNT_COLUMN not in features.columns
    assert features.index.equals(train.index)
    spec.validate_feature_frame(features)


@pytest.mark.unit
def test_scaled_amount_uses_frozen_training_statistics(make_transactions, spec) -> None:
    train = make_transactions(rows=60)
    validation = make_transactions(rows=20, base_amount=900.0)

    fitted = fit_preprocessor(train, spec)
    before = fitted.as_dict()
    features = fitted.transform(validation)

    expected = (
        np.log1p(validation[AMOUNT_COLUMN].to_numpy(dtype=float)) - fitted.amount_scaler.mean
    ) / fitted.amount_scaler.std
    np.testing.assert_allclose(
        features[spec.amount.scaled_column].to_numpy(dtype=float), expected, rtol=1e-12
    )
    # Transforming validation/test never refits or mutates the state.
    assert fitted.as_dict() == before


@pytest.mark.unit
def test_target_values_never_influence_features(make_transactions, spec) -> None:
    frame = make_transactions(rows=40, fraud_rows=9)
    flipped = frame.assign(**{LABEL_COLUMN: 1 - frame[LABEL_COLUMN]})

    fitted = fit_preprocessor(frame, spec)
    pd.testing.assert_frame_equal(fitted.transform(frame), fitted.transform(flipped))


@pytest.mark.unit
def test_future_rows_do_not_change_earlier_features(make_transactions, spec) -> None:
    frame = make_transactions(rows=24, step_seconds=3_600)
    cutoff = int(frame.index[11])
    changed = frame.copy()
    changed.loc[changed.index > cutoff, AMOUNT_COLUMN] += 1_000.0

    fitted = fit_preprocessor(frame, spec)
    before = fitted.transform(frame)
    after = fitted.transform(changed)

    earlier = before.index <= cutoff
    pd.testing.assert_frame_equal(before.loc[earlier], after.loc[earlier])


@pytest.mark.unit
def test_repeated_runs_are_deterministic(make_transactions, spec) -> None:
    train = make_transactions(rows=45)
    frame = make_transactions(rows=15, base_amount=50.0)

    first = fit_preprocessor(train, spec)
    second = fit_preprocessor(train, spec)
    assert first.as_dict() == second.as_dict()
    pd.testing.assert_frame_equal(first.transform(frame), second.transform(frame))


@pytest.mark.unit
def test_single_row_transform_matches_the_batch(make_transactions, spec) -> None:
    """Serving parity: one row transformed alone equals the same row in a batch."""
    train = make_transactions(rows=30)
    fitted = fit_preprocessor(train, spec)
    batch = fitted.transform(train)

    for position in (0, 7, len(train) - 1):
        single = fitted.transform(train.iloc[[position]])
        pd.testing.assert_frame_equal(single, batch.iloc[[position]])


@pytest.mark.unit
def test_fitted_preprocessor_round_trips_through_json(make_transactions, spec) -> None:
    import json

    train = make_transactions(rows=35)
    fitted = fit_preprocessor(train, spec)
    restored = FittedPreprocessor.from_dict(json.loads(json.dumps(fitted.as_dict())))

    assert restored.as_dict() == fitted.as_dict()
    pd.testing.assert_frame_equal(restored.transform(train), fitted.transform(train))


@pytest.mark.unit
def test_hour_of_day_wraps_within_the_capture_window(make_transactions, spec) -> None:
    frame = make_transactions(rows=4, step_seconds=3_600)
    frame[TIME_COLUMN] = [0.0, 3_600.0, 86_400.0, 90_000.0]
    features = fit_preprocessor(frame, spec).transform(frame)
    assert features[spec.time.hour_of_day_column].tolist() == [0.0, 1.0, 0.0, 1.0]


@pytest.mark.unit
def test_log1p_domain_and_values() -> None:
    np.testing.assert_allclose(log1p_amount(np.array([0.0, np.e - 1.0])), [0.0, 1.0])
    with pytest.raises(FeatureBuildError, match="negative"):
        log1p_amount(np.array([-0.5]))
    with pytest.raises(FeatureBuildError, match="non-finite"):
        log1p_amount(np.array([np.nan]))


@pytest.mark.unit
def test_negative_amounts_are_rejected(make_transactions, spec) -> None:
    frame = make_transactions(rows=20)
    frame.loc[frame.index[3], AMOUNT_COLUMN] = -1.0
    with pytest.raises(FeatureBuildError, match="negative"):
        fit_preprocessor(frame, spec)


@pytest.mark.unit
def test_missing_values_are_rejected(make_transactions, spec) -> None:
    frame = make_transactions(rows=20)
    frame.loc[frame.index[4], "V3"] = np.nan
    with pytest.raises(FeatureBuildError, match="missing value"):
        fit_preprocessor(frame, spec)


@pytest.mark.unit
def test_non_binary_target_is_rejected(make_transactions, spec) -> None:
    frame = make_transactions(rows=20)
    frame.loc[frame.index[1], LABEL_COLUMN] = 2
    with pytest.raises(FeatureBuildError, match="binary"):
        fit_preprocessor(frame, spec)


@pytest.mark.unit
def test_empty_frame_is_rejected(spec) -> None:
    with pytest.raises(FeatureBuildError, match="empty"):
        fit_preprocessor(
            pd.DataFrame(columns=[TIME_COLUMN, AMOUNT_COLUMN, *spec.passthrough]), spec
        )


@pytest.mark.unit
def test_constant_training_amount_cannot_be_scaled(make_transactions, spec) -> None:
    frame = make_transactions(rows=20).assign(**{AMOUNT_COLUMN: 12.5})
    with pytest.raises(PreprocessingError, match="standard deviation"):
        fit_preprocessor(frame, spec)
