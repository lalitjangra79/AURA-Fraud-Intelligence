"""Tests for hyperparameter tuning helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.features.spec import load_feature_spec
from src.models.base import ModelError
from src.models.optimization import tune_model
from src.preprocessing.preprocessor import fit_preprocessor
from src.preprocessing.split import SplitFractions, chronological_split

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


def _prepare(make_transactions):
    frame = make_transactions(rows=80, fraud_rows=0, step_seconds=10)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    spec = load_feature_spec(FEATURE_CONFIG)
    split = chronological_split(frame, SplitFractions(train=0.6, validation=0.2, test=0.2))
    preprocessor = fit_preprocessor(split.train, spec)
    train_features = preprocessor.transform(split.train)
    validation_features = preprocessor.transform(split.validation)
    return (
        train_features,
        split.train[spec.target],
        validation_features,
        split.validation[spec.target],
    )


@pytest.mark.unit
def test_tune_model_returns_result(make_transactions) -> None:
    train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    result = tune_model(
        "logistic_regression",
        train_features,
        y_train,
        validation_features,
        y_validation,
        param_grid={"C": [0.5, 1.0]},
        random_seed=1,
        n_iter=2,
    )
    assert result.model_name == "logistic_regression"
    assert result.n_trials == 2
    assert result.best_params in ({"C": 0.5}, {"C": 1.0})
    assert result.best_training_result is not None


@pytest.mark.unit
def test_tune_model_rejects_unknown_model(make_transactions) -> None:
    train_features, y_train, validation_features, y_validation = _prepare(make_transactions)
    with pytest.raises(ModelError):
        tune_model(
            "unknown",
            train_features,
            y_train,
            validation_features,
            y_validation,
            param_grid={},
        )
