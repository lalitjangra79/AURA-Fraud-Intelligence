"""Bounded hyperparameter search for the Phase 6 tree candidates.

Search is performed by fitting on the training partition and scoring on the validation
partition. The test partition is not a parameter of any function here, so it cannot
influence a hyperparameter. Candidate evaluation is deterministic given a seed.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.models.base import ModelConfig, ModelError, TrainingResult
from src.models.trainer import train_and_evaluate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchTrial:
    """One evaluated hyperparameter combination."""

    params: dict[str, Any]
    validation_average_precision: float | None
    validation_roc_auc: float | None
    training_seconds: float
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": dict(self.params),
            "validation_average_precision": self.validation_average_precision,
            "validation_roc_auc": self.validation_roc_auc,
            "training_seconds": self.training_seconds,
            "error": self.error,
        }


@dataclass(frozen=True)
class TuningResult:
    """Outcome of a hyperparameter search."""

    model_name: str
    best_params: dict[str, Any]
    best_score: float | None
    best_training_result: TrainingResult | None
    trials: list[SearchTrial]
    search_seconds: float
    random_seed: int
    random_state: int
    n_trials: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "best_params": dict(self.best_params),
            "best_validation_average_precision": self.best_score,
            "search_seconds": self.search_seconds,
            "random_seed": self.random_seed,
            "n_trials": self.n_trials,
            "trials": [trial.as_dict() for trial in self.trials],
        }


def _param_combinations(param_grid: dict[str, list[Any]]) -> Generator[dict[str, Any], None, None]:
    if not param_grid:
        yield {}
        return
    keys = list(param_grid)
    values = [param_grid[key] for key in keys]
    for combination in itertools.product(*values):
        yield dict(zip(keys, combination, strict=False))


def _sample_combinations(
    param_grid: dict[str, list[Any]],
    *,
    n_iter: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    all_combinations = list(_param_combinations(param_grid))
    if n_iter >= len(all_combinations):
        return all_combinations
    indices = rng.choice(len(all_combinations), size=n_iter, replace=False)
    return [all_combinations[int(index)] for index in indices]


def tune_model(
    model_name: str,
    train_features: pd.DataFrame,
    y_train: pd.Series | np.ndarray | list[int],
    validation_features: pd.DataFrame,
    y_validation: pd.Series | np.ndarray | list[int],
    *,
    param_grid: dict[str, list[Any]],
    random_seed: int = 42,
    n_iter: int | None = None,
    threshold: float = 0.5,
) -> TuningResult:
    """Tune one candidate by validation average precision.

    Args:
        model_name: One of the supported model names.
        train_features: Training feature matrix.
        y_train: Training labels.
        validation_features: Validation feature matrix.
        y_validation: Validation labels used only for scoring.
        param_grid: Mapping of parameter name to candidate values.
        random_seed: Seed for deterministic sampling and estimator reproducibility.
        n_iter: Number of random combinations to evaluate. ``None`` evaluates the full grid.
        threshold: Threshold recorded with validation metrics.

    Returns:
        A :class:`TuningResult`.
    """
    if model_name not in {"logistic_regression", "random_forest", "xgboost"}:
        raise ModelError(f"unsupported model for tuning: {model_name!r}")
    if n_iter is not None and n_iter < 1:
        raise ModelError("n_iter must be a positive integer or None")

    rng = np.random.default_rng(random_seed)
    if n_iter is None:
        combinations = list(_param_combinations(param_grid))
    else:
        combinations = _sample_combinations(param_grid, n_iter=n_iter, rng=rng)

    started = time.perf_counter()
    trials: list[SearchTrial] = []
    best_result: TrainingResult | None = None
    best_score: float | None = None
    best_params: dict[str, Any] = {}

    for combination in combinations:
        params = dict(combination)
        config = ModelConfig(name=model_name, params=params, random_seed=random_seed)
        trial_started = time.perf_counter()
        try:
            result = train_and_evaluate(
                config,
                train_features,
                y_train,
                validation_features,
                y_validation,
                threshold=threshold,
            )
            score = result.validation_metrics.average_precision
            roc_auc = result.validation_metrics.roc_auc
            trial = SearchTrial(
                params=params,
                validation_average_precision=score,
                validation_roc_auc=roc_auc,
                training_seconds=time.perf_counter() - trial_started,
                error=None,
            )
            trials.append(trial)
            if best_score is None or (score is not None and score > best_score):
                best_score = score
                best_result = result
                best_params = dict(params)
        except (ModelError, ValueError) as exc:
            trials.append(
                SearchTrial(
                    params=params,
                    validation_average_precision=None,
                    validation_roc_auc=None,
                    training_seconds=time.perf_counter() - trial_started,
                    error=str(exc),
                )
            )
            logger.warning("Tuning trial failed for %s with %s: %s", model_name, params, exc)

    elapsed = time.perf_counter() - started
    return TuningResult(
        model_name=model_name,
        best_params=best_params,
        best_score=best_score,
        best_training_result=best_result,
        trials=trials,
        search_seconds=elapsed,
        random_seed=random_seed,
        random_state=random_seed,
        n_trials=len(trials),
    )
