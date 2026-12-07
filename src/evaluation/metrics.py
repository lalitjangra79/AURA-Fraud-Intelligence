"""Threshold-based and ranking metrics for a rare positive class.

Fraud (``Class == 1``) is the positive class everywhere in this module. Two families of numbers
are reported and they answer different questions:

* **Ranking metrics** — average precision (PR-AUC) and ROC-AUC — do not depend on a threshold.
  Average precision is the primary comparison metric because the positive class is ~0.17 %:
  ROC-AUC stays flattering when the negative class is huge, whereas PR-AUC only improves when
  frauds are actually ranked above legitimate transactions.
* **Threshold metrics** — precision, recall, F1, the confusion matrix, false positives and false
  negatives — are computed at an explicit threshold, 0.5 by default in this phase.

Accuracy is reported only for completeness. Predicting "legitimate" for every row would score
~99.8 % accuracy here, so accuracy is never used to rank or select a model.

Undefined metrics are never silently replaced by a number that looks valid. A metric that cannot
be computed is stored as ``None`` and named in ``undefined_metrics``; standard zero-division
conventions (precision = 0 when nothing is predicted positive) are flagged the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD: Final[float] = 0.5

METRIC_DEFINITIONS: Final[dict[str, str]] = {
    "average_precision": (
        "Area under the precision-recall curve (sklearn average_precision_score). Primary "
        "ranking metric; threshold-free."
    ),
    "roc_auc": (
        "Area under the ROC curve. Threshold-free but insensitive to class prevalence, so it is "
        "secondary here."
    ),
    "precision": "TP / (TP + FP) at the stated threshold.",
    "recall": "TP / (TP + FN) at the stated threshold.",
    "f1": "Harmonic mean of precision and recall at the stated threshold.",
    "accuracy": (
        "Informational only: (TP + TN) / N. At ~0.17 % prevalence it is dominated by the "
        "negative class and must never be used to rank models."
    ),
}


class MetricError(ValueError):
    """Raised when predictions cannot be scored."""


@dataclass(frozen=True)
class ConfusionMatrix:
    """Confusion counts with fraud as the positive class.

    Attributes:
        true_positives: Fraud predicted as fraud.
        false_positives: Legitimate predicted as fraud.
        true_negatives: Legitimate predicted as legitimate.
        false_negatives: Fraud predicted as legitimate (a missed fraud).
    """

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    @property
    def total(self) -> int:
        """Number of scored rows."""
        return (
            self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        )

    def as_dict(self) -> dict[str, int]:
        """Return a JSON-serialisable representation."""
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
        }


@dataclass(frozen=True)
class EvaluationMetrics:
    """Everything measured for one model on one partition at one threshold.

    Attributes:
        threshold: Probability cut-off used for precision/recall/F1 and the confusion matrix.
        support_positive: Rows with ``Class == 1``.
        support_negative: Rows with ``Class == 0``.
        average_precision: PR-AUC, or ``None`` when it is undefined.
        roc_auc: ROC-AUC, or ``None`` when it is undefined.
        precision: Precision at ``threshold`` (0.0 when nothing is predicted positive).
        recall: Recall at ``threshold``, or ``None`` when there are no positives.
        f1: F1 at ``threshold``.
        accuracy: Informational accuracy; never used for ranking.
        confusion: Confusion counts at ``threshold``.
        classification_report: sklearn classification report as a dictionary.
        undefined_metrics: Names of metrics that are undefined or zero-division conventions.
    """

    threshold: float
    support_positive: int
    support_negative: int
    average_precision: float | None
    roc_auc: float | None
    precision: float
    recall: float | None
    f1: float
    accuracy: float
    confusion: ConfusionMatrix
    classification_report: dict[str, Any]
    undefined_metrics: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation including metric definitions."""
        return {
            "threshold": self.threshold,
            "support_positive": self.support_positive,
            "support_negative": self.support_negative,
            "average_precision": self.average_precision,
            "roc_auc": self.roc_auc,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "confusion_matrix": self.confusion.as_dict(),
            "false_positives": self.confusion.false_positives,
            "false_negatives": self.confusion.false_negatives,
            "classification_report": self.classification_report,
            "undefined_metrics": list(self.undefined_metrics),
            "metric_definitions": dict(METRIC_DEFINITIONS),
        }

    @property
    def ranking_value(self) -> float | None:
        """The primary comparison value (average precision), or ``None`` if undefined."""
        return self.average_precision


def validate_scores(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> None:
    """Validate label/score arrays before scoring.

    Args:
        y_true: Binary labels in ``{0, 1}``.
        y_score: Predicted probabilities in ``[0, 1]``.
        threshold: Decision threshold in ``[0, 1]``.

    Raises:
        MetricError: If arrays differ in length, are empty, contain non-finite or out-of-domain
            values, or labels are not binary.
    """
    if y_true.shape != y_score.shape:
        raise MetricError(
            f"labels and scores have different shapes: {y_true.shape} vs {y_score.shape}"
        )
    if y_true.size == 0:
        raise MetricError("cannot evaluate an empty partition")
    if not np.all(np.isfinite(y_score)):
        raise MetricError("scores contain non-finite values")
    if np.any((y_score < 0.0) | (y_score > 1.0)):
        raise MetricError("scores must be probabilities in [0, 1]")
    invalid = sorted(set(np.unique(y_true).tolist()) - {0, 1})
    if invalid:
        raise MetricError(f"labels must be binary {{0, 1}}, found {invalid}")
    if not 0.0 <= threshold <= 1.0:
        raise MetricError(f"threshold must be in [0, 1], found {threshold!r}")


def evaluate_predictions(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> EvaluationMetrics:
    """Score probabilities against binary labels at an explicit threshold.

    Args:
        y_true: Ground-truth binary labels, ``1`` = fraud.
        y_score: Predicted fraud probabilities.
        threshold: Cut-off for the hard prediction; 0.5 by default and recorded in the result.

    Returns:
        An :class:`EvaluationMetrics` instance.

    Raises:
        MetricError: If the inputs are invalid.

    Notes:
        With only one class present, ROC-AUC and average precision are reported as ``None`` and
        flagged, because neither can measure ranking quality without both classes.
    """
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    validate_scores(labels, scores, threshold)

    support_positive = int((labels == 1).sum())
    support_negative = int((labels == 0).sum())
    single_class = support_positive == 0 or support_negative == 0

    undefined: list[str] = []
    average_precision: float | None
    roc_auc: float | None
    if single_class:
        average_precision = None
        roc_auc = None
        undefined.extend(["average_precision", "roc_auc"])
    else:
        average_precision = float(average_precision_score(labels, scores))
        roc_auc = float(roc_auc_score(labels, scores))

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    confusion = ConfusionMatrix(
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
    )

    if confusion.true_positives + confusion.false_positives == 0:
        undefined.append("precision")
    if support_positive == 0:
        undefined.append("recall")

    precision = float(precision_score(labels, predictions, zero_division=0))
    f1 = float(f1_score(labels, predictions, zero_division=0))
    recall = float(recall_score(labels, predictions, zero_division=0)) if support_positive else None
    accuracy = float((predictions == labels).mean())

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["legitimate", "fraud"],
        output_dict=True,
        zero_division=0,
    )

    return EvaluationMetrics(
        threshold=float(threshold),
        support_positive=support_positive,
        support_negative=support_negative,
        average_precision=average_precision,
        roc_auc=roc_auc,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        confusion=confusion,
        classification_report=report,
        undefined_metrics=tuple(sorted(set(undefined))),
    )


def rank_by_average_precision(
    results: dict[str, EvaluationMetrics],
) -> list[tuple[str, float]]:
    """Rank models by validation average precision, highest first.

    Models whose average precision is undefined are listed last with ``-inf`` so they can never
    be selected by accident.

    Args:
        results: Mapping of model name to its validation metrics.

    Returns:
        ``(model_name, average_precision)`` pairs sorted for comparison.
    """
    pairs = [
        (name, metrics.average_precision if metrics.average_precision is not None else -np.inf)
        for name, metrics in results.items()
    ]
    return sorted(pairs, key=lambda item: (-item[1], item[0]))
