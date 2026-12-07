"""Run the Phase 6 optimization, threshold selection and explainability pipeline.

Pipeline: load frozen Phase 4 artefacts -> verify them -> reconstruct train/validation ->
fit preprocessing from Phase 4 (never refit) -> transform train and validation only ->
train Phase 5 baselines -> tune Random Forest and XGBoost on validation average precision ->
select the best candidate -> assess calibration on training predictions -> select and freeze
an operating threshold on validation -> compute SHAP explanations -> persist a versioned
bundle and write the Phase 6 reports.

The test partition is reconstructed but is never transformed, scored, tuned on or used for
selection. It exists only so the script can prove it was not touched.
"""

from __future__ import annotations  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.evaluation.calibration import (  # noqa: E402
    assess_calibration,
    brier_score,
    fit_isotonic_calibrator,
)
from src.evaluation.report import build_comparison_payload  # noqa: E402
from src.evaluation.threshold import (  # noqa: E402
    compare_thresholds,
    cost_sensitive_threshold,
    load_threshold_costs,
)
from src.explainability.explainer import (  # noqa: E402
    compute_shap_values,
    global_importance_from_shap,
    local_explanations,
    save_summary_plot,
    shap_available,
)
from src.features.spec import FeatureSpec, FeatureSpecError, load_feature_spec  # noqa: E402
from src.ingestion.loader import DatasetError, load_raw_transactions, sha256_of_file  # noqa: E402
from src.ingestion.schema import DATASET_CSV_NAME  # noqa: E402
from src.ingestion.validator import validate_transactions  # noqa: E402
from src.models.base import ModelError, TrainingResult  # noqa: E402
from src.models.config import load_models_config  # noqa: E402
from src.models.optimization import tune_model  # noqa: E402
from src.models.persistence import (  # noqa: E402
    ARTIFACT_SECURITY_WARNING,
    BundleError,
    load_bundle,
    save_bundle,
    sha256_file,
)
from src.models.trainer import predict_scores, train_and_evaluate, validate_feature_matrix  # noqa: E402
from src.preprocessing.preprocessor import FittedPreprocessor, PreprocessingError  # noqa: E402
from src.preprocessing.split import (  # noqa: E402
    PARTITION_NAMES,
    SplitError,
    SplitResult,
    chronological_split,
    load_split_config,
)
from src.preprocessing.validation import assert_preprocessing_ready  # noqa: E402

logger = logging.getLogger("aura.optimize_models")

DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")
DEFAULT_SPLIT_CONFIG = Path("configs/split.yaml")
DEFAULT_FEATURE_CONFIG = Path("configs/features.yaml")
DEFAULT_TUNING_CONFIG = Path("configs/tuning.yaml")
DEFAULT_THRESHOLD_CONFIG = Path("configs/thresholds.yaml")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 6 optimization and explainability.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("CREDITCARD_DATA_FILE", f"data/raw/{DATASET_CSV_NAME}")),
    )
    parser.add_argument("--phase4-dir", type=Path, default=Path("data/processed/phase4"))
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    parser.add_argument("--tuning-config", type=Path, default=DEFAULT_TUNING_CONFIG)
    parser.add_argument("--threshold-config", type=Path, default=DEFAULT_THRESHOLD_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models/phase6"))
    parser.add_argument("--final-dir", type=Path, default=Path("artifacts/models/phase6_selected"))
    parser.add_argument("--report-dir", type=Path, default=Path("docs/reports"))
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def _load_phase4(phase4_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec_path = phase4_dir / "feature_spec.json"
    preprocessor_path = phase4_dir / "preprocessor.json"
    summary_path = phase4_dir / "partition_summary.json"
    for required in (spec_path, preprocessor_path, summary_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Phase 4 artefact missing: {required}. Run scripts/build_features.py first."
            )
    return (
        json.loads(spec_path.read_text(encoding="utf-8")),
        json.loads(preprocessor_path.read_text(encoding="utf-8")),
        json.loads(summary_path.read_text(encoding="utf-8")),
    )


def _verify_partitions(result: SplitResult, summary_payload: dict[str, Any]) -> None:
    expected = {entry["partition"]: entry for entry in summary_payload["split"]["partitions"]}
    actual = {summary.name: summary for summary in result.summaries()}
    for name in PARTITION_NAMES:
        if name not in expected or name not in actual:
            raise ValueError(f"missing partition summary for '{name}'")
        exp = expected[name]
        got = actual[name]
        checks = [
            ("rows", exp["rows"], got.rows),
            ("fraud_rows", exp["fraud_rows"], got.fraud_rows),
        ]
        for label, wanted, found in checks:
            if wanted != found:
                raise ValueError(
                    f"partition '{name}' {label} mismatch: Phase 4 has {wanted}, reconstructed {found}."
                )
    if int(summary_payload["split"]["partitions"][0]["rows"]) != int(result.train.shape[0]):
        raise ValueError("training row count changed since Phase 4")


def _library_versions() -> dict[str, str]:
    import importlib.metadata as metadata

    def safe_version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "not-installed"

    return {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "numpy": safe_version("numpy"),
        "pandas": safe_version("pandas"),
        "scikit-learn": safe_version("scikit-learn"),
        "xgboost": safe_version("xgboost"),
        "shap": safe_version("shap"),
        "joblib": safe_version("joblib"),
    }


def _save_result_bundle(
    result: TrainingResult,
    *,
    args: Any,
    spec: FeatureSpec,
    preprocessor: FittedPreprocessor,
    dataset_sha256: str,
    preprocessing_sha256: str,
    library_versions: dict[str, str],
    subdir: str,
) -> Path:
    output_dir = args.output_dir / subdir
    bundle_dir = save_bundle(
        result,
        feature_spec=spec.as_dict(),
        preprocessor_payload=preprocessor.as_dict(),
        dataset_sha256=dataset_sha256,
        preprocessing_sha256=preprocessing_sha256,
        output_dir=output_dir,
        library_versions=library_versions,
        model_version=f"phase6-{subdir}-1",
    )
    return bundle_dir


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")

    try:
        spec_payload, preprocessor_payload, summary_payload = _load_phase4(args.phase4_dir)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.error("%s", exc)
        return 2

    try:
        spec = FeatureSpec.from_dict(spec_payload)
    except FeatureSpecError as exc:
        logger.error("invalid feature spec: %s", exc)
        return 1
    try:
        preprocessor = FittedPreprocessor.from_dict(preprocessor_payload)
    except PreprocessingError as exc:
        logger.error("invalid preprocessor: %s", exc)
        return 1
    if preprocessor.spec.as_dict() != spec.as_dict():
        logger.error("preprocessor spec does not match feature_spec.json")
        return 1

    try:
        frame = load_raw_transactions(args.data)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 2
    validation_result = validate_transactions(frame)
    if not validation_result.is_valid:
        logger.error("dataset validation failed")
        return 1

    try:
        split_config = load_split_config(args.split_config)
        feature_spec_yaml = load_feature_spec(args.feature_config)
        assert_preprocessing_ready(frame)
        split_result = chronological_split(
            frame,
            split_config.fractions,
            time_column=split_config.time_column,
            label_column=split_config.label_column,
        )
        _verify_partitions(split_result, summary_payload)
    except (SplitError, FeatureSpecError, ValueError) as exc:
        logger.error("Phase 6 setup failed: %s", exc)
        return 1

    if feature_spec_yaml.as_dict() != spec.as_dict():
        logger.error("configs/features.yaml disagrees with Phase 4 feature specification")
        return 1

    try:
        train_features = preprocessor.transform(split_result.train)
        validation_features = preprocessor.transform(split_result.validation)
    except Exception as exc:  # noqa: BLE001
        logger.error("preprocessing transform failed: %s", exc)
        return 1

    feature_names = tuple(spec.feature_names)
    try:
        validate_feature_matrix(train_features, expected_features=feature_names, context="training")
        validate_feature_matrix(
            validation_features, expected_features=feature_names, context="validation"
        )
    except ModelError as exc:
        logger.error("%s", exc)
        return 1
    if spec.target in train_features.columns or spec.target in validation_features.columns:
        logger.error("target leaked into the feature matrix")
        return 1

    y_train = split_result.train[spec.target]
    y_validation = split_result.validation[spec.target]
    y_train_array = np.asarray(y_train).astype(int)
    y_validation_array = np.asarray(y_validation).astype(int)

    try:
        models_config = load_models_config(args.models_config)
    except ModelError as exc:
        logger.error("invalid model configuration: %s", exc)
        return 1

    try:
        import yaml

        tuning_config = yaml.safe_load(args.tuning_config.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.error("invalid tuning config: %s", exc)
        return 1

    try:
        threshold_costs = load_threshold_costs(args.threshold_config)
    except Exception as exc:  # noqa: BLE001
        logger.error("invalid threshold config: %s", exc)
        return 1

    dataset_sha256 = sha256_of_file(args.data)
    preprocessing_sha256 = sha256_file(args.phase4_dir / "preprocessor.json")
    library_versions = _library_versions()

    results: list[TrainingResult] = []
    tuning_results: dict[str, Any] = {}
    artifact_dirs: dict[str, str] = {}

    # Baseline candidates from Phase 5 configuration.
    logger.info("Training Phase 5 baselines...")
    for name, config in models_config.models.items():
        try:
            training_result = train_and_evaluate(
                config,
                train_features,
                y_train,
                validation_features,
                y_validation,
                threshold=models_config.threshold,
            )
        except (ModelError, ValueError) as exc:
            logger.error("Baseline %s failed: %s", name, exc)
            return 1
        try:
            bundle_dir = _save_result_bundle(
                training_result,
                args=args,
                spec=spec,
                preprocessor=preprocessor,
                dataset_sha256=dataset_sha256,
                preprocessing_sha256=preprocessing_sha256,
                library_versions=library_versions,
                subdir=name,
            )
        except BundleError as exc:
            logger.error("Could not persist %s: %s", name, exc)
            return 1
        artifact_dirs[name] = str(bundle_dir)
        results.append(training_result)
        logger.info("%s baseline AP=%s", name, training_result.validation_metrics.average_precision)

    # Tuned candidates.
    for model_name in ("random_forest", "xgboost"):
        model_tuning_config = tuning_config.get(model_name, {})
        param_grid = model_tuning_config.get("param_grid", {})
        n_iter = model_tuning_config.get("n_iter")
        logger.info("Tuning %s (%s trials)...", model_name, n_iter if n_iter else "full grid")
        tuning_result = tune_model(
            model_name,
            train_features,
            y_train,
            validation_features,
            y_validation,
            param_grid=param_grid,
            random_seed=models_config.random_seed,
            n_iter=n_iter,
            threshold=models_config.threshold,
        )
        tuning_results[model_name] = tuning_result.as_dict()
        best_result = tuning_result.best_training_result
        if best_result is None:
            logger.warning("No successful tuning trial for %s", model_name)
            continue
        subdir = f"{model_name}_tuned"
        try:
            bundle_dir = _save_result_bundle(
                best_result,
                args=args,
                spec=spec,
                preprocessor=preprocessor,
                dataset_sha256=dataset_sha256,
                preprocessing_sha256=preprocessing_sha256,
                library_versions=library_versions,
                subdir=subdir,
            )
        except BundleError as exc:
            logger.error("Could not persist %s: %s", subdir, exc)
            return 1
        artifact_dirs[subdir] = str(bundle_dir)
        results.append(best_result)
        logger.info(
            "%s tuned AP=%s params=%s",
            model_name,
            best_result.validation_metrics.average_precision,
            best_result.config.params,
        )

    # Select best by validation average precision.
    defined = [r for r in results if r.validation_metrics.average_precision is not None]
    if not defined:
        logger.error("No candidate produced a defined validation average precision")
        return 1
    defined.sort(
        key=lambda r: (-(r.validation_metrics.average_precision or float("-inf")), r.model_name)
    )
    selected = defined[0]
    logger.info(
        "Selected model: %s (AP=%s)",
        selected.model_name,
        selected.validation_metrics.average_precision,
    )

    # Calibration: fit isotonic on training predictions only.
    train_scores = predict_scores(
        selected.estimator, train_features, expected_features=selected.feature_names
    )
    validation_scores = predict_scores(
        selected.estimator, validation_features, expected_features=selected.feature_names
    )
    calibrator = None
    try:
        calibrator = fit_isotonic_calibrator(y_train_array, train_scores)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not fit calibrator: %s", exc)
        calibrator = None
    calibration = assess_calibration(y_validation_array, validation_scores, calibrator=calibrator)
    if calibration.applied and calibrator is not None:
        chosen_validation_scores = calibrator.predict(validation_scores)
        chosen_validation_scores = np.clip(
            np.asarray(chosen_validation_scores, dtype=float), 0.0, 1.0
        )
        calibration_note = "Calibrated probabilities used for threshold selection."
    else:
        chosen_validation_scores = validation_scores
        calibration_note = (
            "Uncalibrated probabilities retained; threshold selection uses raw scores."
        )
    brier_before = brier_score(y_validation_array, validation_scores)
    brier_after = (
        brier_score(y_validation_array, chosen_validation_scores) if calibration.applied else None
    )

    # Threshold selection on validation only.
    threshold_comparison = compare_thresholds(
        y_validation_array,
        chosen_validation_scores,
        costs=threshold_costs,
    )
    # Operating threshold: cost-sensitive (stated cost ratio).
    cost_selection = cost_sensitive_threshold(
        y_validation_array, chosen_validation_scores, costs=threshold_costs
    )
    operating_threshold = cost_selection.threshold
    # Also compute F1-optimal for the report (already in comparison).

    # Persist final selected bundle.
    final_result = selected
    try:
        final_bundle_dir = save_bundle(
            final_result,
            feature_spec=spec.as_dict(),
            preprocessor_payload=preprocessor.as_dict(),
            dataset_sha256=dataset_sha256,
            preprocessing_sha256=preprocessing_sha256,
            output_dir=args.final_dir.parent,
            library_versions=library_versions,
            model_version=f"phase6-selected-{selected.model_name}-1",
        )
        # save_bundle writes to output_dir/model_name; move/use expected final_dir
    except BundleError as exc:
        logger.error("Could not persist final model: %s", exc)
        return 1

    # save_bundle's directory is output_dir/model_name; ensure final_dir exists with copy? Instead use final_dir directly:
    # Re-save explicitly to final_dir by creating it as output root with model_name "phase6_selected"?
    # Simpler: use final_dir as bundle dir by writing metadata manually is not needed; keep save_bundle path.
    actual_final_dir = final_bundle_dir
    if actual_final_dir != args.final_dir:
        # copy bundle contents to final_dir for a stable path
        import shutil

        if args.final_dir.exists():
            shutil.rmtree(args.final_dir)
        args.final_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(actual_final_dir, args.final_dir)
        actual_final_dir = args.final_dir

    # Augment metadata with Phase 6 details.
    metadata_path = actual_final_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["selected_threshold"] = float(operating_threshold)
    metadata["threshold_selection"] = {
        "operating_threshold": float(operating_threshold),
        "strategy": "cost_sensitive",
        "costs": threshold_costs.as_dict(),
        "f1_optimal_threshold": float(threshold_comparison["f1_optimal"]["threshold"]),
        "fixed_0.5_threshold": 0.5,
    }
    metadata["calibration"] = {
        "brier_before": brier_before,
        "brier_after": brier_after,
        "applied": calibration.applied,
        "reason": calibration.reason,
        "calibration_note": calibration_note,
    }
    metadata["tuning"] = {
        "best_params": selected.config.params,
        "validation_average_precision": selected.validation_metrics.average_precision,
    }
    metadata["test_partition_used"] = False
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # SHAP explainability.
    shap_dir = args.report_dir
    shap_plot_path = shap_dir / "shap_summary.png"
    shap_global = None
    shap_local = None
    if shap_available():
        try:
            sample_size = min(1000, len(validation_features))
            sample_features = validation_features.iloc[:sample_size]
            shap_values = compute_shap_values(
                selected.estimator, sample_features, feature_names=feature_names
            )
            shap_global = global_importance_from_shap(shap_values, feature_names).as_dict()
            # local explanations for a few rows
            top_indices = sorted(
                range(len(validation_scores)),
                key=lambda i: float(validation_scores[i]),
                reverse=True,
            )[:5]
            # ensure indices within sample
            top_indices = [i for i in top_indices if i < sample_size][:3]
            if not top_indices:
                top_indices = [0]
            base_value = float(np.mean(shap_values))
            shap_local = [
                exp.as_dict()
                for exp in local_explanations(
                    shap_values,
                    feature_names,
                    row_indices=top_indices,
                    top_k=8,
                    base_value=base_value,
                )
            ]
            save_summary_plot(shap_values, sample_features, feature_names, shap_plot_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SHAP computation failed: %s", exc)
            shap_global = None
            shap_local = None
    else:
        logger.warning("SHAP unavailable; skipping explainability artefacts")

    # Build candidate comparison payload (reuse Phase 5 builder for baseline-style report).
    candidate_payload = build_comparison_payload(
        results=results,
        skipped={},
        config=models_config,
        dataset={"sha256": dataset_sha256, "rows": int(frame.shape[0])},
        split=split_result.as_dict(),
        preprocessing={
            "sha256": preprocessing_sha256,
            "fitted_rows": preprocessor.fitted_rows,
            "fitted_time_max_seconds": preprocessor.fitted_time_max,
        },
        artifact_dirs=artifact_dirs,
        library_versions=library_versions,
        generated_at=datetime.now(UTC),
    )
    # Add tuning info.
    candidate_payload["phase"] = 6
    candidate_payload["tuning"] = tuning_results
    candidate_payload["selected_model"] = selected.model_name
    candidate_payload["selected_artifact_dir"] = str(actual_final_dir)
    candidate_payload["calibration"] = {
        "brier_before": brier_before,
        "brier_after": brier_after,
        "applied": calibration.applied,
        "reason": calibration.reason,
    }
    candidate_payload["threshold_selection"] = threshold_comparison
    candidate_payload["operating_threshold"] = float(operating_threshold)
    candidate_payload["shap_available"] = shap_available()
    candidate_payload["shap_plot"] = str(shap_plot_path) if shap_plot_path.is_file() else None

    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "phase6_optimization.json"
    md_path = report_dir / "phase6_optimization.md"
    json_path.write_text(json.dumps(candidate_payload, indent=2) + "\n", encoding="utf-8")

    # Markdown report.
    md_lines = [
        "# AURA — Phase 6 optimization, threshold selection and explainability",
        "",
        f"*Generated {candidate_payload['generated_at_utc']} from validation-partition predictions only.*",
        "",
        "## Selected model",
        "",
        f"- Model: **{selected.model_name}**",
        f"- Validation AP: **{selected.validation_metrics.average_precision}**",
        f"- Operating threshold (cost-sensitive): **{operating_threshold}**",
        f"- Calibration applied: **{calibration.applied}** ({calibration.reason})",
        "",
        "## Candidate comparison (validation only)",
        "",
        "| Model | AP | ROC-AUC | Precision | Recall | F1 | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in defined:
        m = result.validation_metrics
        md_lines.append(
            f"| {result.model_name} | {m.average_precision:.4f} | {m.roc_auc:.4f} | "
            f"{m.precision:.4f} | {m.recall if m.recall is not None else 'n/a'} | {m.f1:.4f} | "
            f"{m.confusion.false_positives} | {m.confusion.false_negatives} |"
        )
    md_lines.extend(
        [
            "",
            "## Tuning",
            "",
        ]
    )
    for model_name, tuning in tuning_results.items():
        md_lines.append(
            f"- **{model_name}**: best AP {tuning['best_validation_average_precision']}, "
            f"{tuning['n_trials']} trials, {tuning['search_seconds']:.1f}s"
        )
        md_lines.append(f"  - best params: `{tuning['best_params']}`")
    md_lines.extend(
        [
            "",
            "## Thresholds (validation only)",
            "",
            "- Fixed 0.5: AP reported at threshold 0.5; see threshold_analysis.md.",
            f"- F1-optimal threshold: {threshold_comparison['f1_optimal']['threshold']}",
            f"- Cost-sensitive threshold: {threshold_comparison['cost_sensitive']['threshold']}",
            f"- Operating threshold frozen: {operating_threshold}",
            f"- Cost assumptions (illustrative): FN={threshold_costs.false_negative:g}, FP={threshold_costs.false_positive:g}",
            "",
            "## Explainability",
            "",
        ]
    )
    if shap_global is not None:
        top = shap_global["ranking"][:10]
        for item in top:
            md_lines.append(f"- `{item['feature']}`: {item['mean_abs_shap']:.6f}")
        if shap_plot_path.is_file():
            md_lines.append(f"- Summary plot: `{shap_plot_path}`")
    else:
        md_lines.append("- SHAP unavailable or failed; no explanations generated.")
    md_lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Validation window is short and contains few positives; metric differences carry sampling noise.",
            "- Cost assumptions are illustrative and must be replaced for real use.",
            "- PCA components V1-V28 are anonymised; SHAP values describe model reliance on components, not original financial features.",
            "- Test partition was not used.",
            "- No production-readiness claim.",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Threshold analysis report.
    threshold_md = report_dir / "threshold_analysis.md"
    threshold_lines = [
        "# AURA — Threshold analysis (validation only)",
        "",
        f"*Generated {candidate_payload['generated_at_utc']}.*",
        "",
        "## Cost assumptions (illustrative, configurable)",
        "",
        f"- False negative (missed fraud) cost: **{threshold_costs.false_negative:g}**",
        f"- False positive (false alarm) cost: **{threshold_costs.false_positive:g}**",
        f"- Ratio FN/FP: **{threshold_costs.false_negative / threshold_costs.false_positive:g}**",
        "- These are not real banking costs; re-state them for deployment.",
        "",
        "## Selected thresholds",
        "",
        "| Strategy | Threshold | Precision | Recall | F1 | FP | FN | Expected cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _row(name: str, payload: dict[str, Any]) -> str:
        m = payload["metrics"]
        cm = m["confusion_matrix"]
        cost = payload.get("expected_cost")
        cost_text = "n/a" if cost is None else f"{cost:.1f}"
        recall = m["recall"]
        recall_text = "n/a" if recall is None else f"{recall:.4f}"
        return (
            f"| {name} | {payload['threshold']:.6f} | {m['precision']:.4f} | {recall_text} | "
            f"{m['f1']:.4f} | {cm['false_positives']} | {cm['false_negatives']} | {cost_text} |"
        )

    threshold_lines.append(_row("Fixed 0.5", threshold_comparison["fixed_0.5"]))
    threshold_lines.append(_row("F1-optimal", threshold_comparison["f1_optimal"]))
    threshold_lines.append(_row("Cost-sensitive", threshold_comparison["cost_sensitive"]))
    threshold_lines.extend(
        [
            "",
            "## Operating threshold",
            "",
            f"The frozen operating threshold is **{operating_threshold:.6f}** (cost-sensitive strategy).",
            "It was selected on validation predictions only; no test label was used.",
            "",
            "## Precision-recall curve",
            "",
            "Precision-recall curve points are stored in `phase6_optimization.json` under "
            "`threshold_selection.precision_recall_curve`.",
            "",
            "## Limitations",
            "",
            "- Thresholds depend on the validation window, which contains few positives.",
            "- Cost assumptions are illustrative.",
            "",
        ]
    )
    threshold_md.write_text("\n".join(threshold_lines), encoding="utf-8")

    # Explainability report.
    explainability_md = report_dir / "explainability.md"
    explain_lines = [
        "# AURA — Explainability",
        "",
        f"*Generated {candidate_payload['generated_at_utc']}.*",
        "",
        f"Model: **{selected.model_name}** (selected by validation average precision).",
        "",
        "## Global feature importance (mean |SHAP|)",
        "",
    ]
    if shap_global is not None:
        for item in shap_global["ranking"]:
            explain_lines.append(f"- `{item['feature']}`: {item['mean_abs_shap']:.6f}")
        if shap_plot_path.is_file():
            explain_lines.append("")
            explain_lines.append(f"Summary/beeswarm plot: `{shap_plot_path}`")
    else:
        explain_lines.append("SHAP unavailable or failed; no global importance computed.")
    explain_lines.extend(
        [
            "",
            "## Local explanations",
            "",
        ]
    )
    if shap_local:
        for exp in shap_local:
            explain_lines.append(f"### Row {exp['row_index']}")
            for contrib in exp["contributions"]:
                explain_lines.append(
                    f"- `{contrib['feature']}`: {contrib['shap_value']:+.6f} ({contrib['direction']})"
                )
            explain_lines.append("")
    else:
        explain_lines.append("No local explanations generated.")
    explain_lines.extend(
        [
            "## Limitations",
            "",
            "- Features V1-V28 are anonymised PCA components. SHAP values describe the model's "
            "reliance on those components; they do not imply original financial meanings.",
            "- Explanations are computed on a sample of the validation window for runtime reasons.",
            "- SHAP values are model-dependent and can be unstable for correlated features.",
            "- No production-readiness claim.",
            "",
        ]
    )
    explainability_md.write_text("\n".join(explain_lines), encoding="utf-8")

    # Reload check for final bundle.
    try:
        loaded = load_bundle(actual_final_dir)
        recomputed = predict_scores(
            loaded.estimator, validation_features, expected_features=loaded.feature_names
        )
        expected = predict_scores(
            selected.estimator, validation_features, expected_features=selected.feature_names
        )
        if not np.allclose(recomputed, expected):
            logger.error("Reloaded final model does not reproduce its validation scores")
            return 1
    except BundleError as exc:
        logger.error("Could not reload final bundle: %s", exc)
        return 1

    _print_summary(selected, operating_threshold, calibration, actual_final_dir, report_dir)
    return 0


def _print_summary(
    selected: TrainingResult,
    operating_threshold: float,
    calibration: Any,
    final_dir: Path,
    report_dir: Path,
) -> None:
    print("AURA — Phase 6 optimization (validation only)")
    print("=" * 90)
    print(f"Selected model: {selected.model_name}")
    print(f"Validation AP: {selected.validation_metrics.average_precision}")
    print(f"Operating threshold: {operating_threshold}")
    print(f"Calibration applied: {calibration.applied}")
    print(f"Final bundle: {final_dir}")
    print(f"Reports: {report_dir}")
    print("Test partition used: False")
    print("Security note: " + ARTIFACT_SECURITY_WARNING)


if __name__ == "__main__":
    sys.exit(main())
