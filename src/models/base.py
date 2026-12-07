"""Shared model configuration and result types.

Every candidate is described by a :class:`ModelConfig` (name, YAML parameters, seed) and produces
a :class:`TrainingResult` (fitted estimator, validation metrics, timing). Keeping both types in
one module is what lets the pipeline treat logistic regression, random forest and XGBoost
identically without special-casing metric code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from src.evaluation.metrics import EvaluationMetrics

SUPPORTED_MODELS: Final[tuple[str, ...]] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)

#: Metrics a Phase 5 comparison may use to rank candidates. Deliberately excludes test-facing or
#: accuracy-based choices.
ALLOWED_RANKING_METRICS: Final[tuple[str, ...]] = ("average_precision", "roc_auc")


class ModelError(ValueError):
    """Base class for model training and configuration failures."""


class ModelDependencyError(ModelError):
    """Raised when an optional model dependency (for example XGBoost) is unavailable."""


@dataclass(frozen=True)
class ModelConfig:
    """One candidate's configuration.

    Attributes:
        name: One of :data:`SUPPORTED_MODELS`.
        params: Estimator keyword arguments from ``configs/models.yaml``.
        random_seed: Seed passed to the estimator so a run is reproducible.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    random_seed: int = 42

    def validate(self) -> None:
        """Check the model name and seed.

        Raises:
            ModelError: If the model is unknown or the seed is negative.
        """
        if self.name not in SUPPORTED_MODELS:
            raise ModelError(
                f"unsupported model {self.name!r}; supported: {list(SUPPORTED_MODELS)}"
            )
        if self.random_seed < 0:
            raise ModelError(f"random_seed must be non-negative, found {self.random_seed}")

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {"name": self.name, "params": dict(self.params), "random_seed": self.random_seed}


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of fitting one candidate and scoring it on validation.

    Attributes:
        model_name: Candidate identifier.
        estimator: Fitted estimator (already trained on the training partition only).
        config: Configuration used for the fit.
        validation_metrics: Metrics on the validation partition at the configured threshold.
        training_seconds: Wall-clock fit time in seconds.
        trained_at: UTC timestamp of the fit.
        train_rows: Number of training rows.
        train_positive: Fraud rows in training.
        train_negative: Legitimate rows in training.
        feature_names: Feature order the estimator was fitted with.
    """

    model_name: str
    estimator: Any
    config: ModelConfig
    validation_metrics: EvaluationMetrics
    training_seconds: float
    trained_at: datetime
    train_rows: int
    train_positive: int
    train_negative: int
    feature_names: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary (without the estimator object)."""
        return {
            "model_name": self.model_name,
            "config": self.config.as_dict(),
            "training_seconds": self.training_seconds,
            "trained_at_utc": self.trained_at.astimezone(UTC).isoformat(),
            "train_rows": self.train_rows,
            "train_positive": self.train_positive,
            "train_negative": self.train_negative,
            "feature_names": list(self.feature_names),
            "validation_metrics": self.validation_metrics.as_dict(),
        }
