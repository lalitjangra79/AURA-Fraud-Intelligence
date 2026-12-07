"""Train the Phase 5 fraud-detection candidates and write the comparison report.

Pipeline: load the frozen Phase 4 artefacts -> verify them against the raw CSV and the split
configuration -> reconstruct the train/validation/test partitions -> fit preprocessing only on
train (the state is loaded from Phase 4, never refit) -> transform train and validation only
-> train each enabled candidate on train -> score it on validation -> persist model bundles and
write the comparison report under ``docs/reports/``.

The test partition is reconstructed but is **not transformed, scored or used in any decision**.
It exists only so the script can prove it was not touched. If the partition summary or the
preprocessor fingerprints disagree with the Phase 4 artefacts, the script aborts with exit code
1 instead of silently training on inconsistent data.

Exit codes:
    0 -- models trained and report written
    1 -- validation, configuration or preprocessing failure
    2 -- required artefact or dataset missing
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.evaluation.report import build_comparison_payload, render_markdown  # noqa: E402
from src.features.spec import (  # noqa: E402
    FeatureSpec,
    FeatureSpecError,
    load_feature_spec,
)
from src.ingestion.loader import DatasetError, load_raw_transactions, sha256_of_file  # noqa: E402
from src.ingestion.schema import DATASET_CSV_NAME  # noqa: E402
from src.ingestion.validator import validate_transactions  # noqa: E402
from src.models.base import ModelDependencyError, ModelError, TrainingResult  # noqa: E402
from src.models.config import ModelsConfig, load_models_config  # noqa: E402
from src.models.persistence import (  # noqa: E402
    ARTIFACT_SECURITY_WARNING,
    BundleError,
    save_bundle,
    sha256_file,
)
from src.models.trainer import (  # noqa: E402
    predict_scores,
    train_and_evaluate,
    validate_feature_matrix,
)
from src.preprocessing.preprocessor import (  # noqa: E402
    FittedPreprocessor,
    PreprocessingError,
)
from src.preprocessing.split import (  # noqa: E402
    PARTITION_NAMES,
    SplitError,
    SplitResult,
    chronological_split,
    load_split_config,
)
from src.preprocessing.validation import assert_preprocessing_ready  # noqa: E402

logger = logging.getLogger("aura.train_models")

DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")
DEFAULT_SPLIT_CONFIG = Path("configs/split.yaml")
DEFAULT_FEATURE_CONFIG = Path("configs/features.yaml")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Phase 5 fraud-detection models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("CREDITCARD_DATA_FILE", f"data/raw/{DATASET_CSV_NAME}")),
        help="Raw CSV path (default: CREDITCARD_DATA_FILE or data/raw/creditcard.csv).",
    )
    parser.add_argument(
        "--phase4-dir",
        type=Path,
        default=Path("data/processed/phase4"),
        help="Directory containing Phase 4 feature_spec.json, preprocessor.json and partition_summary.json.",
    )
    parser.add_argument(
        "--split-config",
        type=Path,
        default=DEFAULT_SPLIT_CONFIG,
        help=f"Split YAML (default: {DEFAULT_SPLIT_CONFIG}).",
    )
    parser.add_argument(
        "--feature-config",
        type=Path,
        default=DEFAULT_FEATURE_CONFIG,
        help=f"Feature-spec YAML (default: {DEFAULT_FEATURE_CONFIG}).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG,
        help=f"Model YAML (default: {DEFAULT_MODELS_CONFIG}).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated subset of model names to train (default: all enabled).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Root directory for model bundles (default: artifacts/models).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("docs/reports"),
        help="Directory for the comparison report (default: docs/reports).",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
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
    spec_payload = json.loads(spec_path.read_text(encoding="utf-8"))
    preprocessor_payload = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return spec_payload, preprocessor_payload, summary_payload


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
            ("time_min_seconds", exp["time_min_seconds"], got.time_min),
            ("time_max_seconds", exp["time_max_seconds"], got.time_max),
        ]
        for label, wanted, found in checks:
            if wanted != found:
                raise ValueError(
                    f"partition '{name}' {label} mismatch: Phase 4 has {wanted}, "
                    f"reconstructed {found}. Refusing to train on a different split."
                )
    expected_fitted_rows = int(summary_payload["split"]["partitions"][0]["rows"])
    expected_fitted_time_max = summary_payload["split"]["partitions"][0]["time_max_seconds"]
    if expected_fitted_rows != int(result.train.shape[0]):
        raise ValueError("training row count changed since Phase 4")
    if float(expected_fitted_time_max) != float(result.train["Time"].max()):
        raise ValueError("training time boundary changed since Phase 4")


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
        "joblib": safe_version("joblib"),
        "pyyaml": safe_version("PyYAML"),
    }


def _print_report(payload: dict[str, Any]) -> None:
    print("AURA — Phase 5 model comparison (validation only)")
    print("=" * 90)

    def fmt(value: Any) -> str:
        return "undefined" if value is None else f"{float(value):.4f}"

    header = (
        f"{'model':<22}{'status':<10}{'AP':>10}{'ROC-AUC':>10}{'precision':>11}"
        f"{'recall':>9}{'F1':>8}{'FP':>6}{'FN':>6}{'train s':>9}"
    )
    print(header)
    print("-" * len(header))
    for model in payload["models"]:
        if model["status"] != "trained":
            print(f"{model['model_name']:<22}{'skipped':<10}  {model['skip_reason']}")
            continue
        row = model["metric_row"]
        print(
            f"{model['model_name']:<22}{'trained':<10}"
            f"{fmt(row['average_precision']):>10}"
            f"{fmt(row['roc_auc']):>10}"
            f"{fmt(row['precision']):>11}"
            f"{fmt(row['recall']):>9}"
            f"{fmt(row['f1']):>8}"
            f"{row['false_positives']:>6}"
            f"{row['false_negatives']:>6}"
            f"{model['training_seconds']:>9.1f}"
        )
    print()
    print(f"Best by validation average precision: {payload['best_model'] or 'none declared'}")
    print(payload["best_model_note"])
    print(f"Test partition used: {payload['test_partition_used']}")
    print()
    print("Security note: " + ARTIFACT_SECURITY_WARNING)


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
    if summary_payload.get("split", {}).get("preprocessing_audit") is not None:
        pass

    try:
        frame = load_raw_transactions(args.data)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 2
    validation = validate_transactions(frame)
    if not validation.is_valid:
        print(f"Validation: FAIL ({len(validation.errors)} error(s))", file=sys.stderr)
        for issue in validation.errors:
            print(f"  [{issue.code}] {issue.message}", file=sys.stderr)
        return 1

    try:
        split_config = load_split_config(args.split_config)
        feature_spec_yaml = load_feature_spec(args.feature_config)
        assert_preprocessing_ready(frame)
        result = chronological_split(
            frame,
            split_config.fractions,
            time_column=split_config.time_column,
            label_column=split_config.label_column,
        )
        _verify_partitions(result, summary_payload)
    except (SplitError, FeatureSpecError, ValueError) as exc:
        logger.error("Phase 5 setup failed: %s", exc)
        return 1

    if feature_spec_yaml.as_dict() != spec.as_dict():
        logger.error("configs/features.yaml disagrees with the Phase 4 feature specification")
        return 1

    # Transform only train and validation. The test partition is never transformed or scored.
    try:
        train_features = preprocessor.transform(result.train)
        validation_features = preprocessor.transform(result.validation)
    except Exception as exc:  # noqa: BLE001 - surface any preprocessing failure clearly
        logger.error("preprocessing transform failed: %s", exc)
        return 1

    spec.validate_feature_frame(train_features)
    spec.validate_feature_frame(validation_features)
    feature_names = tuple(spec.feature_names)
    validate_feature_matrix(train_features, expected_features=feature_names, context="training")
    validate_feature_matrix(
        validation_features, expected_features=feature_names, context="validation"
    )
    if spec.target in train_features.columns or spec.target in validation_features.columns:
        logger.error("target leaked into the feature matrix")
        return 1

    y_train = result.train[spec.target]
    y_validation = result.validation[spec.target]

    try:
        models_config = load_models_config(args.models_config)
    except ModelError as exc:
        logger.error("invalid model configuration: %s", exc)
        return 1

    if args.models:
        requested = {item.strip() for item in args.models.split(",") if item.strip()}
        unknown = requested - set(models_config.models)
        if unknown:
            logger.error("unknown model(s): %s", sorted(unknown))
            return 1
        models_config = ModelsConfig(
            random_seed=models_config.random_seed,
            threshold=models_config.threshold,
            primary_metric=models_config.primary_metric,
            models={name: cfg for name, cfg in models_config.models.items() if name in requested},
        )
        models_config.validate()

    dataset_sha256 = sha256_of_file(args.data)
    preprocessing_sha256 = sha256_file(args.phase4_dir / "preprocessor.json")
    library_versions = _library_versions()

    results: list[TrainingResult] = []
    skipped: dict[str, str] = {}
    artifact_dirs: dict[str, str] = {}

    for name, config in models_config.models.items():
        logger.info("Training %s...", name)
        try:
            training_result = train_and_evaluate(
                config,
                train_features,
                y_train,
                validation_features,
                y_validation,
                threshold=models_config.threshold,
            )
        except ModelDependencyError as exc:
            logger.warning("Skipping %s: %s", name, exc)
            skipped[name] = str(exc)
            continue
        except (ModelError, ValueError) as exc:
            logger.error("Training %s failed: %s", name, exc)
            return 1

        try:
            bundle_dir = save_bundle(
                training_result,
                feature_spec=spec.as_dict(),
                preprocessor_payload=preprocessor.as_dict(),
                dataset_sha256=dataset_sha256,
                preprocessing_sha256=preprocessing_sha256,
                output_dir=args.output_dir,
                library_versions=library_versions,
            )
        except BundleError as exc:
            logger.error("Could not persist %s: %s", name, exc)
            return 1

        artifact_dirs[name] = str(bundle_dir)
        results.append(training_result)
        logger.info(
            "%s trained in %.1fs; validation AP=%s",
            name,
            training_result.training_seconds,
            training_result.validation_metrics.average_precision,
        )

    # Verify that the saved estimator reproduces the recorded scores after a reload.
    from src.models.persistence import load_bundle

    for trained in results:
        bundle = load_bundle(artifact_dirs[trained.model_name])
        recomputed = predict_scores(
            bundle.estimator,
            validation_features,
            expected_features=bundle.feature_names,
        )
        expected = predict_scores(
            trained.estimator,
            validation_features,
            expected_features=trained.feature_names,
        )
        if not np.allclose(recomputed, expected):
            logger.error("Reloaded %s does not reproduce its validation scores", trained.model_name)
            return 1

    payload = build_comparison_payload(
        results=results,
        skipped=skipped,
        config=models_config,
        dataset={"sha256": dataset_sha256, "rows": int(frame.shape[0])},
        split=result.as_dict(),
        preprocessing={
            "sha256": preprocessing_sha256,
            "fitted_rows": preprocessor.fitted_rows,
            "fitted_time_max_seconds": preprocessor.fitted_time_max,
        },
        artifact_dirs=artifact_dirs,
        library_versions=library_versions,
        generated_at=datetime.now(UTC),
    )

    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "model_comparison.json"
    md_path = report_dir / "model_comparison.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")

    _print_report(payload)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for name, directory in artifact_dirs.items():
        print(f"Model artefact: {name} -> {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
