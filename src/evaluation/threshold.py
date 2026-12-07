"""Threshold selection and cost-sensitive operating-point analysis.

All threshold decisions are made on validation predictions. The test partition is never a
parameter of any function in this module, so it cannot influence a threshold.

Costs are relative and illustrative only: they express how much worse a false negative
(missed fraud) is than a false positive (false alarm) in the units chosen by the caller.
They are not real banking costs and must be re-stated for any real deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    EvaluationMetrics,
    MetricError,
    evaluate_predictions,
)

DEFAULT_COST_FALSE_NEGATIVE: Final[float] = 100.0
DEFAULT_COST_FALSE_POSITIVE: Final[float] = 1.0
DEFAULT_THRESHOLD_GRID_SIZE: Final[int] = 1001


class ThresholdError(ValueError):
    """Raised when threshold inputs or cost assumptions are invalid."""


@dataclass(frozen=True)
class ThresholdCosts:
    """Relative costs used for cost-sensitive threshold selection."""

    false_negative: float = DEFAULT_COST_FALSE_NEGATIVE
    false_positive: float = DEFAULT_COST_FALSE_POSITIVE

    def validate(self) -> None:
        for name, value in (
            ("false_negative", self.false_negative),
            ("false_positive", self.false_positive),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ThresholdError(
                    f"{name} cost must be a finite positive number, found {value!r}"
                )

    def as_dict(self) -> dict[str, float]:
        return {
            "false_negative": float(self.false_negative),
            "false_positive": float(self.false_positive),
            "cost_ratio_fn_over_fp": float(self.false_negative / self.false_positive),
        }


@dataclass(frozen=True)
class ThresholdEvaluation:
    """Metrics and expected cost at one threshold."""

    threshold: float
    metrics: EvaluationMetrics
    expected_cost: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "expected_cost": self.expected_cost,
            "metrics": self.metrics.as_dict(),
        }


@dataclass(frozen=True)
class ThresholdSelection:
    """A chosen operating threshold and the evidence behind it."""

    name: str
    threshold: float
    metrics: EvaluationMetrics
    rationale: str
    costs: ThresholdCosts | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "rationale": self.rationale,
            "costs": self.costs.as_dict() if self.costs is not None else None,
            "metrics": self.metrics.as_dict(),
        }


def validate_threshold(value: float) -> None:
    if not np.isfinite(value) or not 0.0 <= float(value) <= 1.0:
        raise ThresholdError(f"threshold must be in [0, 1], found {value!r}")


def expected_cost_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    costs: ThresholdCosts,
) -> float:
    costs.validate()
    validate_threshold(threshold)
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    predictions = (scores >= threshold).astype(int)
    false_positives = int(((predictions == 1) & (labels == 0)).sum())
    false_negatives = int(((predictions == 0) & (labels == 1)).sum())
    return float(false_positives * costs.false_positive + false_negatives * costs.false_negative)


def threshold_grid(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    size: int = DEFAULT_THRESHOLD_GRID_SIZE,
    include_scores: bool = True,
) -> list[float]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if labels.shape != scores.shape or labels.size == 0:
        raise MetricError("labels and scores must have the same non-empty shape")
    candidates: set[float] = {0.0, 1.0, DEFAULT_THRESHOLD}
    candidates.update(float(x) for x in np.linspace(0.0, 1.0, size))
    if include_scores:
        candidates.update(float(x) for x in scores)
    return sorted(candidates)


def evaluate_thresholds(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    thresholds: list[float],
    *,
    costs: ThresholdCosts | None = None,
) -> list[ThresholdEvaluation]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if labels.shape != scores.shape:
        raise MetricError("labels and scores must have the same shape")
    if labels.size == 0:
        raise MetricError("cannot evaluate an empty partition")
    resolved_costs = costs if costs is not None else ThresholdCosts()
    if costs is not None:
        resolved_costs.validate()

    seen: set[float] = set()
    unique_thresholds: list[float] = []
    for threshold in thresholds:
        validate_threshold(float(threshold))
        key = round(float(threshold), 12)
        if key in seen:
            continue
        seen.add(key)
        unique_thresholds.append(float(threshold))

    results: list[ThresholdEvaluation] = []
    for threshold in sorted(unique_thresholds):
        metrics = evaluate_predictions(labels, scores, threshold=threshold)
        cost_value = None
        if costs is not None:
            cost_value = expected_cost_at_threshold(labels, scores, threshold, resolved_costs)
        results.append(
            ThresholdEvaluation(threshold=threshold, metrics=metrics, expected_cost=cost_value)
        )
    return results


def f1_optimal_threshold(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    *,
    thresholds: list[float] | None = None,
) -> ThresholdSelection:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    candidates = thresholds if thresholds is not None else threshold_grid(labels, scores)
    evaluations = evaluate_thresholds(labels, scores, candidates)
    if not evaluations:
        raise ThresholdError("no candidate thresholds to evaluate")
    best = max(evaluations, key=lambda item: (item.metrics.f1, -item.threshold))
    return ThresholdSelection(
        name="f1_optimal",
        threshold=best.threshold,
        metrics=best.metrics,
        rationale=(
            "Threshold that maximises validation F1. F1 treats false positives and false "
            "negatives symmetrically, which is only a proxy for business cost."
        ),
        costs=None,
    )


def cost_sensitive_threshold(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    costs: ThresholdCosts | None = None,
    *,
    thresholds: list[float] | None = None,
) -> ThresholdSelection:
    resolved_costs = costs if costs is not None else ThresholdCosts()
    resolved_costs.validate()
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    candidates = thresholds if thresholds is not None else threshold_grid(labels, scores)
    evaluations = evaluate_thresholds(labels, scores, candidates, costs=resolved_costs)
    if not evaluations:
        raise ThresholdError("no candidate thresholds to evaluate")
    best = min(
        evaluations,
        key=lambda item: (
            item.expected_cost if item.expected_cost is not None else float("inf"),
            item.threshold,
        ),
    )
    return ThresholdSelection(
        name="cost_sensitive",
        threshold=best.threshold,
        metrics=best.metrics,
        rationale=(
            f"Threshold that minimises expected relative cost on validation with "
            f"false_negative={resolved_costs.false_negative:g} and "
            f"false_positive={resolved_costs.false_positive:g} (illustrative ratio, not a "
            "real banking cost)."
        ),
        costs=resolved_costs,
    )


def precision_recall_curve_points(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
) -> dict[str, Any]:
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    if labels.shape != scores.shape or labels.size == 0:
        raise MetricError("labels and scores must have the same non-empty shape")
    unique_classes = set(np.unique(labels).tolist())
    if len(unique_classes) < 2:
        raise MetricError("precision-recall curve requires both classes")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    return {
        "precision": [float(x) for x in precision],
        "recall": [float(x) for x in recall],
        "thresholds": [float(x) for x in thresholds],
    }


def load_threshold_costs(path: str | Path) -> ThresholdCosts:
    """Load relative costs from a YAML file.

    The file must contain a ``costs`` mapping with ``false_negative`` and
    ``false_positive``. Missing values fall back to the illustrative defaults.
    """
    from pathlib import Path

    import yaml

    resolved = Path(path)
    if not resolved.is_file():
        raise ThresholdError(f"threshold configuration not found: {resolved}")
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ThresholdError(f"invalid YAML in {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ThresholdError(f"threshold configuration must be a mapping: {resolved}")
    costs_payload = payload.get("costs", {})
    if not isinstance(costs_payload, dict):
        raise ThresholdError("'costs' must be a mapping")
    false_negative = float(costs_payload.get("false_negative", DEFAULT_COST_FALSE_NEGATIVE))
    false_positive = float(costs_payload.get("false_positive", DEFAULT_COST_FALSE_POSITIVE))
    costs = ThresholdCosts(false_negative=false_negative, false_positive=false_positive)
    costs.validate()
    return costs


def compare_thresholds(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    *,
    costs: ThresholdCosts | None = None,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    resolved_costs = costs if costs is not None else ThresholdCosts()
    resolved_costs.validate()
    grid = thresholds if thresholds is not None else threshold_grid(labels, scores)

    fixed = ThresholdSelection(
        name="fixed_0.5",
        threshold=DEFAULT_THRESHOLD,
        metrics=evaluate_predictions(labels, scores, threshold=DEFAULT_THRESHOLD),
        rationale="Fixed default threshold of 0.5, used as the Phase 5 comparison point.",
        costs=None,
    )
    f1_selection = f1_optimal_threshold(labels, scores, thresholds=grid)
    cost_selection = cost_sensitive_threshold(labels, scores, costs=resolved_costs, thresholds=grid)

    return {
        "costs": resolved_costs.as_dict(),
        "fixed_0.5": fixed.as_dict(),
        "f1_optimal": f1_selection.as_dict(),
        "cost_sensitive": cost_selection.as_dict(),
        "all_thresholds": [
            evaluation.as_dict()
            for evaluation in evaluate_thresholds(labels, scores, grid, costs=resolved_costs)
        ],
        "precision_recall_curve": precision_recall_curve_points(labels, scores),
    }
