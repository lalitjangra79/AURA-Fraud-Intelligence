"""Tests for the Phase 5 training helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.spec import load_feature_spec
from src.models.base import ModelConfig, ModelError
from src.models.trainer import (
    predict_scores,
    scale_pos_weight_from_labels,
    train_and_evaluate,
    validate_feature_matrix,
    validate_training_labels,
)
from src.preprocessing.preprocessor import fit_preprocessor
from src.preprocessing.split import SplitFractions, chronological_split

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


def _prepare(make_transactions) -> tuple:
    frame = make_transactions(rows=80, fraud_rows=0, step_seconds=10)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    spec = load_feature_spec(FEATURE_CONFIG)
    split = chronological_split(frame, SplitFractions(train=0.6, validation=0.2, test=0.2))
    preprocessor = fit_preprocessor(split.train, spec)
    train_features = preprocessor.transform(split.train)
    validation_features = preprocessor.transform(split.validation)
    y_train = split.train[spec.target]
    y_validation = split.validation[spec.target]
    return spec, train_features, y_train, validation_features, y_validation


@pytest.mark.unit
def test_train_and_evaluate_returns_valid_metrics(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    config = ModelConfig(name="logistic_regression", params={"max_iter": 200}, random_seed=1)
    result = train_and_evaluate(
        config, train_features, y_train, validation_features, y_validation, threshold=0.5
    )
    assert result.model_name == "logistic_regression"
    assert result.feature_names == tuple(spec.feature_names)
    assert result.train_rows == len(train_features)
    assert result.train_positive == int((y_train == 1).sum())
    assert result.validation_metrics.threshold == 0.5
    assert 0.0 <= (result.validation_metrics.average_precision or 0.0) <= 1.0


@pytest.mark.unit
def test_feature_order_is_enforced(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    reordered = validation_features[list(reversed(validation_features.columns))]
    config = ModelConfig(name="logistic_regression", params={"max_iter": 200}, random_seed=1)
    with pytest.raises(ModelError, match="feature order"):
        train_and_evaluate(config, train_features, y_train, reordered, y_validation)


@pytest.mark.unit
def test_target_exclusion(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    assert spec.target not in train_features.columns
    assert spec.target not in validation_features.columns
    # adding target column should fail validation
    polluted = train_features.copy()
    polluted[spec.target] = y_train.to_numpy()
    with pytest.raises(ModelError, match="feature order"):
        train_and_evaluate(
            ModelConfig(name="logistic_regression", params={"max_iter": 200}, random_seed=1),
            polluted,
            y_train,
            validation_features,
            y_validation,
        )


@pytest.mark.unit
def test_train_only_fitting_and_scale_pos_weight(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    labels = y_train.to_numpy().astype(int)
    expected = int((labels == 0).sum()) / int((labels == 1).sum())
    assert scale_pos_weight_from_labels(labels) == pytest.approx(expected)
    config = ModelConfig(name="xgboost", params={"n_estimators": 5}, random_seed=1)
    result = train_and_evaluate(config, train_features, y_train, validation_features, y_validation)
    assert result.estimator.scale_pos_weight == pytest.approx(expected)


@pytest.mark.unit
def test_determinism(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    config = ModelConfig(name="random_forest", params={"n_estimators": 5}, random_seed=5)
    first = train_and_evaluate(config, train_features, y_train, validation_features, y_validation)
    second = train_and_evaluate(config, train_features, y_train, validation_features, y_validation)
    import numpy as np

    s1 = predict_scores(first.estimator, validation_features, expected_features=first.feature_names)
    s2 = predict_scores(
        second.estimator, validation_features, expected_features=second.feature_names
    )
    assert np.allclose(s1, s2)


@pytest.mark.unit
def test_predict_scores_validates_range(make_transactions) -> None:
    spec, train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    config = ModelConfig(name="logistic_regression", params={"max_iter": 200}, random_seed=1)
    result = train_and_evaluate(config, train_features, y_train, validation_features, y_validation)
    scores = predict_scores(
        result.estimator, validation_features, expected_features=result.feature_names
    )
    assert scores.shape == (len(validation_features),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


@pytest.mark.unit
def test_validate_training_labels_rejects_bad() -> None:
    with pytest.raises(ModelError):
        validate_training_labels([0, 1, 2], rows=3)
    with pytest.raises(ModelError):
        validate_training_labels([0, 1], rows=3)
    with pytest.raises(ModelError):
        validate_training_labels([0, float("nan")], rows=2)


@pytest.mark.unit
def test_scale_pos_weight_requires_positive() -> None:
    with pytest.raises(ModelError):
        scale_pos_weight_from_labels(np.array([0, 0, 0]))
    with pytest.raises(ModelError):
        scale_pos_weight_from_labels(np.array([1, 1, 1]))


@pytest.mark.unit
def test_validate_feature_matrix_rejects_non_finite() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan]})
    with pytest.raises(ModelError, match="non-finite"):
        validate_feature_matrix(frame)
    with pytest.raises(ModelError, match="empty"):
        validate_feature_matrix(pd.DataFrame())
