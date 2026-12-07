"""Tests for SHAP explainability helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.explainability.explainer import (
    compute_shap_values,
    global_importance_from_shap,
    local_explanations,
    shap_available,
)
from src.features.spec import load_feature_spec
from src.models.base import ModelConfig
from src.models.trainer import train_and_evaluate
from src.preprocessing.preprocessor import fit_preprocessor
from src.preprocessing.split import SplitFractions, chronological_split

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


def _train(make_transactions):
    frame = make_transactions(rows=80, fraud_rows=0, step_seconds=10)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    spec = load_feature_spec(FEATURE_CONFIG)
    split = chronological_split(frame, SplitFractions(train=0.6, validation=0.2, test=0.2))
    preprocessor = fit_preprocessor(split.train, spec)
    train_features = preprocessor.transform(split.train)
    validation_features = preprocessor.transform(split.validation)
    config = ModelConfig(name="random_forest", params={"n_estimators": 5}, random_seed=1)
    result = train_and_evaluate(
        config,
        train_features,
        split.train[spec.target],
        validation_features,
        split.validation[spec.target],
    )
    return result, validation_features


@pytest.mark.unit
def test_shap_values_shape(make_transactions) -> None:
    if not shap_available():
        pytest.skip("shap not installed")
    result, validation_features = _train(make_transactions)
    values = compute_shap_values(
        result.estimator, validation_features, feature_names=result.feature_names
    )
    assert values.shape == (len(validation_features), len(result.feature_names))
    importance = global_importance_from_shap(values, result.feature_names)
    assert len(importance.mean_abs_shap) == len(result.feature_names)
    explanations = local_explanations(values, result.feature_names, row_indices=[0], top_k=3)
    assert len(explanations) == 1
    assert len(explanations[0].contributions) == 3
