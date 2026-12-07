"""Fit one candidate on the training partition and score it on validation.

The trainer's signature is the leakage guard: training data and validation data arrive as
separate arguments, and nothing else is accepted. The test partition is not a parameter, so no
code path in this module can fit on it, tune on it or score it.

Feature order is part of the model contract. A matrix whose columns differ from the training
order is rejected instead of being silently reindexed, because a reordered silent fix would make
serving-time predictions differ from training-time ones.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import EvaluationMetrics, evaluate_predictions
from src.models.base import ModelConfig, ModelError, TrainingResult
from src.models.baseline import build_estimator


def validate_feature_matrix(
    features: pd.DataFrame,
    *,
    expected_features: tuple[str, ...] | None = None,
    context: str = "features",
) -> None:
    """Validate a model matrix: shape, finite values and exact column order.

    Args:
        features: Candidate matrix.
        expected_features: Required column order; ``None`` accepts any order (used for train).
        context: Label used in error messages.

    Raises:
        ModelError: If the matrix is empty, contains non-numeric/non-finite values, or its
            columns differ from ``expected_features``.
    """
    if features.empty:
        raise ModelError(f"{context} matrix is empty")
    if not all(pd.api.types.is_numeric_dtype(features[column]) for column in features.columns):
        raise ModelError(f"{context} matrix contains non-numeric columns")
    values = features.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ModelError(f"{context} matrix contains non-finite values")

    present = tuple(map(str, features.columns))
    if expected_features is not None and present != expected_features:
        missing = [name for name in expected_features if name not in present]
        unexpected = [name for name in present if name not in expected_features]
        raise ModelError(
            f"{context} feature order does not match the training contract; "
            f"missing={missing}, unexpected={unexpected}. "
            "Feature order is part of the model contract and is never reindexed silently."
        )


def validate_training_labels(
    labels: pd.Series | np.ndarray | list[int], *, rows: int
) -> np.ndarray:
    """Validate binary training labels.

    Args:
        labels: Candidate labels.
        rows: Expected number of labels (must match the matrix).

    Returns:
        Integer label array.

    Raises:
        ModelError: If lengths differ, values are missing, or labels are not binary.
    """
    values = np.asarray(labels)
    if values.size != rows:
        raise ModelError(f"labels have {values.size} rows but the matrix has {rows}")
    if pd.isna(values).any():
        raise ModelError("labels contain missing values")
    array = values.astype(int)
    invalid = sorted(set(np.unique(array).tolist()) - {0, 1})
    if invalid:
        raise ModelError(f"labels must be binary {{0, 1}}, found {invalid}")
    return array


def scale_pos_weight_from_labels(labels: np.ndarray) -> float:
    """Compute ``n_negative / n_positive`` from training labels only.

    Args:
        labels: Binary training labels.

    Returns:
        The positive-class weight.

    Raises:
        ModelError: If the training partition has no fraud rows (the weight would be infinite).
    """
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives < 1:
        raise ModelError(
            "training labels contain no fraud rows; scale_pos_weight would be infinite and "
            "no classifier can learn the positive class"
        )
    if negatives < 1:
        raise ModelError("training labels contain no legitimate rows")
    return negatives / positives


def predict_scores(
    estimator: Any,
    features: pd.DataFrame,
    *,
    expected_features: tuple[str, ...],
) -> np.ndarray:
    """Return fraud probabilities for a feature matrix, enforcing the training order.

    Args:
        estimator: Fitted classifier exposing ``predict_proba``.
        features: Matrix to score.
        expected_features: Training-time feature order.

    Returns:
        One-dimensional array of probabilities for ``Class == 1``.

    Raises:
        ModelError: If the matrix is invalid or the estimator returns an unexpected shape.
    """
    validate_feature_matrix(features, expected_features=expected_features, context="scoring")
    if not hasattr(estimator, "predict_proba"):
        raise ModelError(f"{type(estimator).__name__} does not expose predict_proba")
    probabilities = np.asarray(estimator.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ModelError(
            f"predict_proba must return (n_rows, 2), found shape {probabilities.shape}"
        )
    scores = probabilities[:, 1]
    if not np.all(np.isfinite(scores)) or np.any((scores < 0.0) | (scores > 1.0)):
        raise ModelError("predict_proba returned values outside [0, 1]")
    return scores


def train_and_evaluate(
    config: ModelConfig,
    train_features: pd.DataFrame,
    y_train: pd.Series | np.ndarray | list[int],
    validation_features: pd.DataFrame,
    y_validation: pd.Series | np.ndarray | list[int],
    *,
    threshold: float = 0.5,
) -> TrainingResult:
    """Fit ``config`` on the training rows and evaluate it on validation.

    Args:
        config: Candidate configuration.
        train_features: Training feature matrix (the only fitting input).
        y_train: Training labels.
        validation_features: Validation feature matrix, scored without refitting anything.
        y_validation: Validation labels, used only for scoring.
        threshold: Decision threshold for the threshold metrics.

    Returns:
        A :class:`TrainingResult`.

    Raises:
        ModelError: If the matrices or labels are invalid, or training fails.
    """
    config.validate()
    validate_feature_matrix(train_features, context="training")
    feature_names = tuple(map(str, train_features.columns))

    y_train_array = validate_training_labels(y_train, rows=len(train_features))
    y_validation_array = validate_training_labels(y_validation, rows=len(validation_features))
    validate_feature_matrix(
        validation_features,
        expected_features=feature_names,
        context="validation",
    )

    scale_pos_weight = (
        scale_pos_weight_from_labels(y_train_array) if config.name == "xgboost" else None
    )

    estimator = build_estimator(config, scale_pos_weight=scale_pos_weight)

    started = datetime.now(UTC)
    started_timer = time.perf_counter()
    try:
        estimator.fit(train_features, y_train_array)
    except (ValueError, TypeError) as exc:
        raise ModelError(f"model '{config.name}' failed to fit: {exc}") from exc
    elapsed = time.perf_counter() - started_timer

    scores = predict_scores(estimator, validation_features, expected_features=feature_names)
    metrics: EvaluationMetrics = evaluate_predictions(
        y_validation_array, scores, threshold=threshold
    )

    return TrainingResult(
        model_name=config.name,
        estimator=estimator,
        config=config,
        validation_metrics=metrics,
        training_seconds=elapsed,
        trained_at=started,
        train_rows=int(len(train_features)),
        train_positive=int((y_train_array == 1).sum()),
        train_negative=int((y_train_array == 0).sum()),
        feature_names=feature_names,
    )
