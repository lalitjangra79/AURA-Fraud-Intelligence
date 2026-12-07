"""Build the Phase 5 model-comparison report.

The report is generated from :class:`TrainingResult` objects that were scored on the validation
partition. It never receives test predictions, and its JSON explicitly records that the test
partition was not used, so a reader can audit the selection basis.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.models.base import TrainingResult
from src.models.config import ModelsConfig


def _metric_row(result: TrainingResult) -> dict[str, Any]:
    metrics = result.validation_metrics
    return {
        "average_precision": metrics.average_precision,
        "roc_auc": metrics.roc_auc,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "accuracy_informational": metrics.accuracy,
        "false_positives": metrics.confusion.false_positives,
        "false_negatives": metrics.confusion.false_negatives,
        "undefined_metrics": list(metrics.undefined_metrics),
    }


def build_comparison_payload(
    *,
    results: list[TrainingResult],
    skipped: dict[str, str],
    config: ModelsConfig,
    dataset: dict[str, Any],
    split: dict[str, Any],
    preprocessing: dict[str, Any],
    artifact_dirs: dict[str, str],
    library_versions: dict[str, str],
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the machine-readable comparison payload.

    Args:
        results: Successfully trained candidates.
        skipped: Model name to the reason it was not trained.
        config: Training configuration that produced the results.
        dataset: Dataset identity (SHA-256 and row count).
        split: Phase 4 split description.
        preprocessing: Preprocessing identity and fitted boundary.
        artifact_dirs: Model name to bundle directory.
        library_versions: Package versions.
        generated_at: Report timestamp (UTC now by default).

    Returns:
        A JSON-serialisable dictionary.
    """
    ranked = sorted(
        results,
        key=lambda result: (
            -(result.validation_metrics.average_precision or float("-inf")),
            result.model_name,
        ),
    )

    models: list[dict[str, Any]] = []
    for result in ranked:
        metrics = result.validation_metrics
        models.append(
            {
                "model_name": result.model_name,
                "status": "trained",
                "config": result.config.as_dict(),
                "training_seconds": result.training_seconds,
                "trained_at_utc": result.trained_at.astimezone(UTC).isoformat(),
                "threshold": metrics.threshold,
                "validation_metrics": metrics.as_dict(),
                "metric_row": _metric_row(result),
                "confusion_matrix": metrics.confusion.as_dict(),
                "artifact_dir": artifact_dirs.get(result.model_name),
                "reproducibility": {
                    "random_seed": result.config.random_seed,
                    "dataset_sha256": dataset.get("sha256"),
                    "preprocessing_sha256": preprocessing.get("sha256"),
                    "library_versions": dict(library_versions),
                },
            }
        )
    for name, reason in sorted(skipped.items()):
        models.append({"model_name": name, "status": "skipped", "skip_reason": reason})

    defined = [
        result for result in ranked if result.validation_metrics.average_precision is not None
    ]
    best_model: str | None = None
    best_note = "No candidate produced a defined average precision."
    if defined:
        best_model = defined[0].model_name
        best_value = defined[0].validation_metrics.average_precision
        if len(defined) == 1:
            best_note = (
                f"Only {best_model} produced a defined validation average precision "
                f"({best_value:.4f}); superiority over the others is not established."
            )
        else:
            runner_up = defined[1].validation_metrics.average_precision
            if runner_up is not None and best_value is not None and best_value > runner_up:
                best_note = (
                    f"{best_model} has the highest validation average precision "
                    f"({best_value:.4f} vs {runner_up:.4f}). This is a validation-window "
                    "comparison, not a test result and not a production claim."
                )
            else:
                best_model = None
                best_note = (
                    "Validation average precision is tied or undefined between candidates; "
                    "no model is declared superior."
                )

    return {
        "phase": 5,
        "generated_at_utc": (generated_at or datetime.now(UTC)).astimezone(UTC).isoformat(),
        "primary_metric": config.primary_metric,
        "threshold": config.threshold,
        "selection_basis": (
            "Validation partition only. Average precision (PR-AUC) ranks candidates; the test "
            "partition was not scored and no test label influenced training or selection."
        ),
        "dataset": dataset,
        "split": split,
        "preprocessing": preprocessing,
        "library_versions": library_versions,
        "models": models,
        "ranking_by_validation_average_precision": [
            {
                "rank": position,
                "model_name": result.model_name,
                "average_precision": result.validation_metrics.average_precision,
            }
            for position, result in enumerate(defined, start=1)
        ],
        "best_model": best_model,
        "best_model_note": best_note,
        "test_partition_used": False,
        "imbalance_strategy": {
            "logistic_regression": "class_weight='balanced'",
            "random_forest": "class_weight='balanced_subsample'",
            "xgboost": "scale_pos_weight = n_negative / n_positive from training labels",
            "resampling": "none (no SMOTE in this phase)",
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the comparison payload as a human-readable Markdown report."""
    lines: list[str] = [
        "# AURA — Phase 5 model comparison",
        "",
        f"*Generated {payload['generated_at_utc']} from validation-partition predictions only.*",
        "",
        "## Selection rule",
        "",
        f"- Primary metric: **{payload['primary_metric']}** (validation PR-AUC).",
        f"- Decision threshold for precision/recall/F1: **{payload['threshold']}**.",
        f"- Dataset SHA-256: `{payload['dataset'].get('sha256')}`.",
        f"- Preprocessing fingerprint: `{payload['preprocessing'].get('sha256')}`.",
        "- The test partition was **not scored**; no test label influenced training, tuning or "
        "selection.",
        "",
        "## Results",
        "",
        "| Model | AP | ROC-AUC | Precision | Recall | F1 | FP | FN | Train (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(value: Any, digits: int = 4) -> str:
        return "undefined" if value is None else f"{float(value):.{digits}f}"

    for model in payload["models"]:
        if model["status"] != "trained":
            continue
        row = model["metric_row"]
        lines.append(
            "| {name} | {ap} | {roc} | {precision} | {recall} | {f1} | {fp} | {fn} | {secs:.1f} |".format(
                name=model["model_name"],
                ap=fmt(row["average_precision"]),
                roc=fmt(row["roc_auc"]),
                precision=fmt(row["precision"]),
                recall=fmt(row["recall"]),
                f1=fmt(row["f1"]),
                fp=row["false_positives"],
                fn=row["false_negatives"],
                secs=model["training_seconds"],
            )
        )

    lines.extend(
        [
            "",
            "## Outcome",
            "",
            f"- Best by validation average precision: **{payload['best_model'] or 'none declared'}**.",
            f"- {payload['best_model_note']}",
            "",
        ]
    )

    skipped = [model for model in payload["models"] if model["status"] == "skipped"]
    if skipped:
        lines.extend(["## Skipped candidates", ""])
        for model in skipped:
            lines.append(f"- `{model['model_name']}`: {model['skip_reason']}")
        lines.append("")

    lines.extend(
        [
            "## Why PR-AUC, not accuracy",
            "",
            'Fraud is ~0.17 % of rows. A constant "legitimate" prediction already scores about '
            "99.8 % accuracy while catching nothing, so accuracy cannot separate a useful model "
            "from a useless one. PR-AUC only rises when frauds are ranked above legitimate "
            "transactions, which is the decision the system actually makes. ROC-AUC is reported "
            "for reference but stays optimistic under this prevalence.",
            "",
            "## Imbalance handling",
            "",
        ]
    )
    for key, value in payload["imbalance_strategy"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Metrics describe one short capture window: validation has few positives, so "
            "differences between candidates carry sampling noise.",
            "- The threshold is fixed at 0.5 for this comparison; it is not tuned here and is not "
            "an operating point.",
            "- Models use anonymised PCA components, so no result supports a business rule about "
            "why a transaction was flagged.",
            "- Nothing in this report demonstrates production readiness.",
            "",
        ]
    )
    return "\n".join(lines)
