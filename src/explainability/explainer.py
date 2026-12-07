"""SHAP-based explainability for the selected tree model.

SHAP is an optional dependency. Functions that need it raise a clear
:class:`ModelDependencyError` when it is missing, while availability checks let callers
degrade gracefully.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.models.base import ModelDependencyError

logger = logging.getLogger(__name__)

DEFAULT_TOP_K: Final[int] = 10


def shap_available() -> bool:
    """Return whether SHAP can be imported."""
    try:
        import shap  # noqa: F401
    except ImportError:
        return False
    return True


def _import_shap() -> Any:
    try:
        import shap
    except ImportError as exc:
        raise ModelDependencyError(
            "SHAP is not installed. Install the optional ML extra with "
            '`pip install -e ".[ml]"` (or `pip install "shap>=0.45"`) to compute explanations.'
        ) from exc
    return shap


def _normalise_shap_values(raw: Any, n_rows: int, n_features: int) -> np.ndarray:
    """Normalise SHAP's various output shapes to (n_rows, n_features)."""
    if isinstance(raw, list):
        # binary classification: list of [class 0, class 1]
        raw = raw[1] if len(raw) == 2 else raw[-1]
    array = np.asarray(raw)
    if array.ndim == 3:
        # (n_rows, n_features, n_outputs) or (n_outputs, n_rows, n_features)
        if array.shape[0] == n_rows and array.shape[1] == n_features:
            array = array[:, :, 1] if array.shape[2] > 1 else array[:, :, 0]
        elif array.shape[1] == n_rows and array.shape[2] == n_features:
            array = array[1] if array.shape[0] > 1 else array[0]
    if array.ndim != 2 or array.shape != (n_rows, n_features):
        raise ValueError(
            f"could not normalise SHAP output to ({n_rows}, {n_features}); got shape {array.shape}"
        )
    return np.asarray(array, dtype=float)


@dataclass(frozen=True)
class GlobalImportance:
    """Global feature importance from mean absolute SHAP."""

    feature_names: tuple[str, ...]
    mean_abs_shap: tuple[float, ...]

    def ranked(self) -> list[tuple[str, float]]:
        """Return (feature, importance) pairs sorted descending."""
        pairs = list(zip(self.feature_names, self.mean_abs_shap, strict=False))
        return sorted(pairs, key=lambda item: (-item[1], item[0]))

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean_abs_shap": list(self.mean_abs_shap),
            "ranking": [{"feature": name, "mean_abs_shap": value} for name, value in self.ranked()],
        }


@dataclass(frozen=True)
class LocalExplanation:
    """Top-k signed SHAP contributions for one row."""

    row_index: int
    base_value: float
    contributions: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "base_value": self.base_value,
            "contributions": self.contributions,
        }


_EXPLAINER_CACHE_LIMIT: Final[int] = 8

# One TreeExplainer is expensive to build, so scoring reuses it per estimator. The estimator
# itself is held alongside its explainer to keep the id() key stable for the cache lifetime.
_EXPLAINER_CACHE: dict[int, tuple[Any, Any]] = {}


def _get_tree_explainer(shap_module: Any, estimator: Any) -> Any:
    """Return a cached ``TreeExplainer`` for ``estimator``, building it on first use."""
    key = id(estimator)
    cached = _EXPLAINER_CACHE.get(key)
    if cached is not None and cached[0] is estimator:
        return cached[1]
    explainer = shap_module.TreeExplainer(estimator)
    if len(_EXPLAINER_CACHE) >= _EXPLAINER_CACHE_LIMIT:
        _EXPLAINER_CACHE.pop(next(iter(_EXPLAINER_CACHE)))
    _EXPLAINER_CACHE[key] = (estimator, explainer)
    return explainer


def compute_shap_values(
    estimator: Any,
    features: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Compute SHAP values for a fitted tree estimator.

    Returns an array of shape (n_rows, n_features) for the fraud (positive) class.
    """
    shap = _import_shap()
    if feature_names is None:
        feature_names = tuple(map(str, features.columns))
    if tuple(map(str, features.columns)) != feature_names:
        raise ValueError("feature order does not match the provided feature names")
    try:
        explainer = _get_tree_explainer(shap, estimator)
        raw = explainer.shap_values(features)
    except Exception as exc:  # noqa: BLE001 - surface SHAP failures clearly
        raise ModelDependencyError(f"SHAP TreeExplainer failed: {exc}") from exc
    return _normalise_shap_values(raw, len(features), len(feature_names))


def global_importance_from_shap(
    shap_values: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> GlobalImportance:
    """Compute mean absolute SHAP importance per feature."""
    array = np.asarray(shap_values, dtype=float)
    names = tuple(str(name) for name in feature_names)
    if array.ndim != 2 or array.shape[1] != len(names):
        raise ValueError(f"shap_values must have shape (n_rows, {len(names)}), found {array.shape}")
    importance = np.mean(np.abs(array), axis=0)
    return GlobalImportance(feature_names=names, mean_abs_shap=tuple(float(x) for x in importance))


def local_explanations(
    shap_values: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
    *,
    row_indices: list[int] | None = None,
    top_k: int = DEFAULT_TOP_K,
    base_value: float = 0.0,
) -> list[LocalExplanation]:
    """Build top-k local explanations for selected rows."""
    array = np.asarray(shap_values, dtype=float)
    names = [str(name) for name in feature_names]
    if array.ndim != 2 or array.shape[1] != len(names):
        raise ValueError(f"shap_values must have shape (n_rows, {len(names)})")
    if row_indices is None:
        row_indices = list(range(min(len(array), 5)))
    results: list[LocalExplanation] = []
    for row_index in row_indices:
        if row_index < 0 or row_index >= len(array):
            raise ValueError(f"row_index {row_index} is out of range")
        values = array[row_index]
        order = sorted(range(len(names)), key=lambda i: abs(values[i]), reverse=True)[:top_k]
        contributions = [
            {
                "feature": names[i],
                "shap_value": float(values[i]),
                "direction": "increases_fraud_risk" if values[i] > 0 else "decreases_fraud_risk",
            }
            for i in order
        ]
        results.append(
            LocalExplanation(
                row_index=row_index, base_value=float(base_value), contributions=contributions
            )
        )
    return results


def save_summary_plot(
    shap_values: np.ndarray,
    features: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
    path: Path | str,
) -> bool:
    """Save a SHAP summary (beeswarm) plot. Returns True on success."""
    if not shap_available():
        logger.warning("SHAP is unavailable; skipping summary plot")
        return False
    shap = _import_shap()
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib is unavailable; skipping summary plot")
        return False

    names = [str(name) for name in feature_names]
    try:
        shap.summary_plot(shap_values, features, feature_names=names, show=False)
        plt.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not save SHAP summary plot: %s", exc)
        return False
