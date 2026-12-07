"""Estimator builders for the Phase 5 candidates.

All three candidates receive the same leak-free inputs and handle imbalance inside the estimator,
using weights derived from the training labels only:

* logistic regression — ``class_weight="balanced"``
* random forest — ``class_weight="balanced_subsample"``
* XGBoost — ``scale_pos_weight = n_negative / n_positive`` computed from ``y_train``

No resampling is performed. ``class_weight``, ``random_state`` and ``scale_pos_weight`` are
reserved keys: they are set by this module from the validated configuration so a YAML edit cannot
silently change the imbalance strategy or the seed.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.models.base import ModelConfig, ModelDependencyError, ModelError

logger = logging.getLogger(__name__)

RESERVED_PARAMS: Final[frozenset[str]] = frozenset(
    {"class_weight", "random_state", "scale_pos_weight"}
)


def _params(config: ModelConfig, extra_reserved: tuple[str, ...] = ()) -> dict[str, Any]:
    reserved = RESERVED_PARAMS | set(extra_reserved)
    offending = sorted(set(config.params) & reserved)
    if offending:
        raise ModelError(
            f"model '{config.name}' may not set reserved parameter(s) {offending}; "
            "the pipeline controls imbalance handling and reproducibility"
        )
    return dict(config.params)


def build_logistic_regression(config: ModelConfig) -> LogisticRegression:
    """Build the weighted logistic-regression baseline.

    Args:
        config: Candidate configuration.

    Returns:
        An unfitted ``LogisticRegression``.
    """
    params = _params(config)
    params.setdefault("max_iter", 2_000)
    params.setdefault("solver", "lbfgs")
    return LogisticRegression(
        class_weight="balanced",
        random_state=config.random_seed,
        **params,
    )


def build_random_forest(config: ModelConfig) -> RandomForestClassifier:
    """Build the class-weighted random forest.

    Args:
        config: Candidate configuration.

    Returns:
        An unfitted ``RandomForestClassifier``.
    """
    params = _params(config)
    params.setdefault("n_jobs", -1)
    return RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=config.random_seed,
        **params,
    )


def _import_xgboost() -> Any:
    """Import XGBoost lazily with an actionable error when the extra is missing."""
    try:
        import xgboost
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise ModelDependencyError(
            "XGBoost is not installed. Install the optional ML extra with "
            '`pip install -e ".[ml]"` (or `pip install "xgboost>=2.0"`) to train this candidate.'
        ) from exc
    return xgboost


def build_xgboost(config: ModelConfig, *, scale_pos_weight: float) -> Any:
    """Build the XGBoost candidate with a training-derived positive weight.

    Args:
        config: Candidate configuration.
        scale_pos_weight: ``n_negative / n_positive`` measured on the training labels only.

    Returns:
        An unfitted ``xgboost.XGBClassifier``.

    Raises:
        ModelDependencyError: If XGBoost is not installed.
        ModelError: If ``scale_pos_weight`` is not a positive finite number or reserved params
            were supplied in the configuration.
    """
    if not (scale_pos_weight > 0.0):
        raise ModelError(
            f"scale_pos_weight must be positive, found {scale_pos_weight!r}; it is derived from "
            "the training labels and requires at least one fraud row"
        )
    params = _params(config)
    params.setdefault("n_jobs", -1)
    params.setdefault("tree_method", "hist")
    params.setdefault("eval_metric", "aucpr")
    xgboost = _import_xgboost()
    estimator = xgboost.XGBClassifier(
        random_state=config.random_seed,
        scale_pos_weight=scale_pos_weight,
        **params,
    )
    logger.debug("Built XGBoost with scale_pos_weight=%.4f", scale_pos_weight)
    return estimator


def build_estimator(config: ModelConfig, *, scale_pos_weight: float | None = None) -> Any:
    """Build any supported estimator by name.

    Args:
        config: Candidate configuration.
        scale_pos_weight: Required for XGBoost; ignored by the other candidates.

    Returns:
        An unfitted estimator.

    Raises:
        ModelError: If the model name is unsupported or required arguments are missing.
    """
    config.validate()
    if config.name == "logistic_regression":
        return build_logistic_regression(config)
    if config.name == "random_forest":
        return build_random_forest(config)
    if config.name == "xgboost":
        if scale_pos_weight is None:
            raise ModelError("xgboost requires scale_pos_weight derived from the training labels")
        return build_xgboost(config, scale_pos_weight=scale_pos_weight)
    raise ModelError(f"unsupported model {config.name!r}")
