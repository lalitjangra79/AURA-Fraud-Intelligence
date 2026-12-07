"""Tests for the Phase 5 estimator builders."""

from __future__ import annotations

import pytest

from src.models.base import ModelConfig, ModelDependencyError, ModelError
from src.models.baseline import (
    RESERVED_PARAMS,
    build_estimator,
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
)


@pytest.mark.unit
def test_logistic_regression_handles_imbalance_and_seed() -> None:
    config = ModelConfig(name="logistic_regression", params={"C": 0.5}, random_seed=7)
    estimator = build_logistic_regression(config)
    assert estimator.class_weight == "balanced"
    assert estimator.random_state == 7
    assert estimator.C == 0.5


@pytest.mark.unit
def test_random_forest_handles_imbalance_and_seed() -> None:
    config = ModelConfig(name="random_forest", params={"n_estimators": 5}, random_seed=9)
    estimator = build_random_forest(config)
    assert estimator.class_weight == "balanced_subsample"
    assert estimator.random_state == 9
    assert estimator.n_estimators == 5


@pytest.mark.unit
def test_reserved_params_are_rejected() -> None:
    for name, params in [
        ("logistic_regression", {"class_weight": "balanced"}),
        ("random_forest", {"random_state": 1}),
        ("xgboost", {"scale_pos_weight": 2.0}),
    ]:
        config = ModelConfig(name=name, params=params, random_seed=1)
        with pytest.raises(ModelError, match="reserved parameter"):
            build_estimator(config, scale_pos_weight=2.0) if name == "xgboost" else build_estimator(
                config
            )


@pytest.mark.unit
def test_xgboost_requires_positive_scale_pos_weight() -> None:
    config = ModelConfig(name="xgboost", params={"n_estimators": 3}, random_seed=3)
    with pytest.raises(ModelError, match="scale_pos_weight must be positive"):
        build_xgboost(config, scale_pos_weight=0.0)


@pytest.mark.unit
def test_xgboost_missing_dependency_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.models.baseline as baseline

    def fake_import() -> None:
        raise ModelDependencyError("XGBoost is not installed.")

    monkeypatch.setattr(baseline, "_import_xgboost", fake_import)
    config = ModelConfig(name="xgboost", params={"n_estimators": 3}, random_seed=3)
    with pytest.raises(ModelDependencyError, match="not installed"):
        build_xgboost(config, scale_pos_weight=2.0)


@pytest.mark.unit
def test_build_estimator_dispatches() -> None:
    for name in ("logistic_regression", "random_forest"):
        config = ModelConfig(name=name, params={}, random_seed=1)
        estimator = build_estimator(config)
        assert estimator is not None
    config = ModelConfig(name="xgboost", params={"n_estimators": 2}, random_seed=1)
    estimator = build_estimator(config, scale_pos_weight=4.0)
    assert estimator.scale_pos_weight == 4.0
    assert estimator.random_state == 1


@pytest.mark.unit
def test_reserved_params_set() -> None:
    assert {"class_weight", "random_state", "scale_pos_weight"} <= set(RESERVED_PARAMS)
