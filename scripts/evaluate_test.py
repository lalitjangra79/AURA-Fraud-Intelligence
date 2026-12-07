"""Evaluate the frozen Phase 6 model on the untouched chronological test partition.

Pipeline: load and verify the frozen Phase 4 artefacts and the Phase 6 selected bundle ->
reconstruct train/validation/test -> verify the test partition -> transform train once to
reconstruct the frozen isotonic calibrator (verification only) -> transform test once ->
score test with the frozen model and frozen threshold -> write metrics, uncertainty
estimates, plots and git-ignored prediction artefacts.

The test partition is used only here. No model is retrained, tuned, recalibrated or
selected. The operating threshold is the frozen Phase 6 value (0.449) and is never changed
based on test results.

Exit codes:
    0 -- evaluation completed and reports written
    1 -- validation, configuration, artifact or integrity failure
    2 -- required artefact or dataset missing
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.evaluation.calibration import (  # noqa: E402
    apply_calibrator,
    brier_score,
    fit_isotonic_calibrator,
    reliability_curve,
)
from src.evaluation.metrics import (  # noqa: E402
    EvaluationMetrics,
    evaluate_predictions,
)
from src.evaluation.threshold import (  # noqa: E402
    load_threshold_costs,
    precision_recall_curve_points,
)
from src.features.spec import FeatureSpec, FeatureSpecError, load_feature_spec  # noqa: E402
from src.ingestion.loader import DatasetError, load_raw_transactions, sha256_of_file  # noqa: E402
from src.ingestion.schema import DATASET_CSV_NAME  # noqa: E402
from src.ingestion.validator import validate_transactions  # noqa: E402
from src.models.base import ModelError  # noqa: E402
from src.models.persistence import (  # noqa: E402
    ARTIFACT_SECURITY_WARNING,
    BundleError,
    LoadedBundle,
    load_bundle,
    sha256_file,
)
from src.models.trainer import predict_scores, validate_feature_matrix  # noqa: E402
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

logger = logging.getLogger("aura.evaluate_test")

DEFAULT_SPLIT_CONFIG = Path("configs/split.yaml")
DEFAULT_FEATURE_CONFIG = Path("configs/features.yaml")
DEFAULT_THRESHOLD_CONFIG = Path("configs/thresholds.yaml")
PHASE4_DIR = Path("data/processed/phase4")
PHASE6_DIR = Path("artifacts/models/phase6_selected")
REPORT_DIR = Path("docs/reports")
EVAL_DIR = Path("artifacts/evaluation/phase7")

FROZEN_THRESHOLD = 0.449
EXPECTED_TEST_ROWS = 56962
EXPECTED_TEST_FRAUD = 75
EXPECTED_TEST_TIME_MIN = 145248.0
EXPECTED_TEST_TIME_MAX = 172792.0
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42
Z_95 = 1.959963984540054


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the frozen Phase 6 model on test.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("CREDITCARD_DATA_FILE", f"data/raw/{DATASET_CSV_NAME}")),
    )
    parser.add_argument("--phase4-dir", type=Path, default=PHASE4_DIR)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--threshold-config", type=Path, default=DEFAULT_THRESHOLD_CONFIG)
    parser.add_argument("--bundle-dir", type=Path, default=PHASE6_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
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
            raise FileNotFoundError(f"Phase 4 artefact missing: {required}")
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
        for label, wanted, found in (
            ("rows", exp["rows"], got.rows),
            ("fraud_rows", exp["fraud_rows"], got.fraud_rows),
            ("time_min_seconds", exp["time_min_seconds"], got.time_min),
            ("time_max_seconds", exp["time_max_seconds"], got.time_max),
        ):
            if wanted != found:
                raise ValueError(
                    f"partition '{name}' {label} mismatch: Phase 4 has {wanted}, "
                    f"reconstructed {found}. Refusing to evaluate on a different split."
                )
    if int(summary_payload["split"]["partitions"][0]["rows"]) != int(result.train.shape[0]):
        raise ValueError("training row count changed since Phase 4")


def _verify_test_partition(test_frame: pd.DataFrame) -> None:
    if len(test_frame) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"test partition has {len(test_frame)} rows; expected {EXPECTED_TEST_ROWS}"
        )
    fraud_count = int((test_frame["Class"] == 1).sum())
    if fraud_count != EXPECTED_TEST_FRAUD:
        raise ValueError(
            f"test partition has {fraud_count} fraud cases; expected {EXPECTED_TEST_FRAUD}"
        )
    if float(test_frame["Time"].min()) != EXPECTED_TEST_TIME_MIN:
        raise ValueError("test partition time minimum does not match the documented range")
    if float(test_frame["Time"].max()) != EXPECTED_TEST_TIME_MAX:
        raise ValueError("test partition time maximum does not match the documented range")


def _verify_bundle(
    bundle: LoadedBundle,
    *,
    spec: FeatureSpec,
    preprocessor: FittedPreprocessor,
    phase4_preprocessor_sha: str,
    raw_sha: str,
    phase6_metadata: dict[str, Any],
) -> dict[str, Any]:
    metadata = bundle.metadata
    if metadata.get("bundle_version") != "1":
        raise BundleError("unsupported bundle_version")
    if metadata.get("model_name") != "xgboost":
        raise BundleError(f"unexpected model_name: {metadata.get('model_name')!r}")
    if metadata.get("model_version") != "phase6-selected-xgboost-1":
        raise BundleError(f"unexpected model_version: {metadata.get('model_version')!r}")
    if tuple(metadata.get("feature_names", [])) != tuple(spec.feature_names):
        raise BundleError("bundle feature_names do not match the Phase 4 feature spec")
    if tuple(metadata.get("feature_names", [])) != bundle.feature_names:
        raise BundleError("bundle metadata feature_names do not match LoadedBundle")
    if tuple(bundle.feature_names) != tuple(preprocessor.spec.feature_names):
        raise BundleError("bundle feature order does not match the preprocessor")
    if int(metadata.get("feature_count", -1)) != len(spec.feature_names):
        raise BundleError("bundle feature_count is inconsistent")
    if metadata.get("dataset_sha256") != raw_sha:
        raise BundleError("bundle dataset SHA-256 does not match the raw CSV")
    if metadata.get("preprocessing_sha256") != phase4_preprocessor_sha:
        raise BundleError("bundle preprocessing SHA-256 does not match Phase 4")
    if float(metadata.get("selected_threshold", -1.0)) != FROZEN_THRESHOLD:
        raise BundleError(
            f"bundle selected_threshold {metadata.get('selected_threshold')!r} "
            f"does not match frozen threshold {FROZEN_THRESHOLD}"
        )
    threshold_selection = metadata.get("threshold_selection", {})
    if float(threshold_selection.get("operating_threshold", -1.0)) != FROZEN_THRESHOLD:
        raise BundleError("bundle operating_threshold does not match the frozen threshold")
    calibration = metadata.get("calibration", {})
    if calibration.get("applied") is not True:
        raise BundleError("Phase 6 calibration is not marked as applied")
    if float(calibration.get("brier_before", -1.0)) <= 0.0:
        raise BundleError("Phase 6 calibration Brier metadata is invalid")
    if float(calibration.get("brier_after", -1.0)) <= 0.0:
        raise BundleError("Phase 6 calibration Brier metadata is invalid")
    if phase6_metadata.get("operating_threshold") != FROZEN_THRESHOLD:
        raise BundleError("Phase 6 report operating_threshold does not match the frozen threshold")
    estimator_features = getattr(bundle.estimator, "n_features_in_", None)
    if estimator_features is not None and int(estimator_features) != len(bundle.feature_names):
        raise BundleError("estimator feature count does not match bundle metadata")
    return {
        "model_name": str(metadata["model_name"]),
        "model_version": str(metadata["model_version"]),
        "bundle_version": str(metadata["bundle_version"]),
        "selected_threshold": float(metadata["selected_threshold"]),
        "calibration_applied": bool(calibration["applied"]),
        "phase6_validation_ap": (
            phase6_metadata.get("operating_threshold") and phase6_metadata.get("selected_model")
        ),
    }


def _wilson_ci(successes: int, trials: int) -> list[float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    z = Z_95
    denominator = 1.0 + (z * z) / trials
    centre = (p + (z * z) / (2.0 * trials)) / denominator
    half_width = (
        z * math.sqrt((p * (1.0 - p) / trials) + ((z * z) / (4.0 * trials * trials))) / denominator
    )
    return [max(0.0, centre - half_width), min(1.0, centre + half_width)]


def _bootstrap_intervals(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    ap_values: list[float] = []
    auc_values: list[float] = []
    f1_values: list[float] = []
    brier_values: list[float] = []
    for _ in range(n_replicates):
        sample = rng.integers(0, n, size=n)
        y_sample = y_true[sample]
        score_sample = scores[sample]
        if len(np.unique(y_sample)) < 2:
            continue
        from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

        ap_values.append(float(average_precision_score(y_sample, score_sample)))
        auc_values.append(float(roc_auc_score(y_sample, score_sample)))
        predictions = (score_sample >= threshold).astype(int)
        f1_values.append(float(f1_score(y_sample, predictions, zero_division=0)))
        brier_values.append(float(np.mean((score_sample - y_sample.astype(float)) ** 2)))
    if not ap_values:
        return {"replicates_used": 0}

    def percentile(values: list[float]) -> list[float]:
        return [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]

    return {
        "replicates_requested": n_replicates,
        "replicates_used": len(ap_values),
        "method": (
            "Nonparametric bootstrap over test rows with replacement. Rows are not assumed "
            "independent across time; intervals are descriptive and may be optimistic."
        ),
        "average_precision_ci_95": percentile(ap_values),
        "roc_auc_ci_95": percentile(auc_values),
        "f1_ci_95": percentile(f1_values),
        "brier_ci_95": percentile(brier_values),
    }


def _save_plots(
    *,
    report_dir: Path,
    metrics: EvaluationMetrics,
    y_true: np.ndarray,
    calibrated_scores: np.ndarray,
    threshold: float,
) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # Confusion matrix.
    cm_path = report_dir / "final_test_confusion_matrix.png"
    figure, axis = plt.subplots(figsize=(5, 4))
    matrix = np.array(
        [
            [metrics.confusion.true_negatives, metrics.confusion.false_positives],
            [metrics.confusion.false_negatives, metrics.confusion.true_positives],
        ]
    )
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Predicted legitimate", "Predicted fraud"])
    axis.set_yticks([0, 1], labels=["Actual legitimate", "Actual fraud"])
    axis.set_title("Final test confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(cm_path, dpi=150)
    plt.close(figure)
    paths["confusion_matrix"] = str(cm_path)

    # Precision-recall curve.
    pr_path = report_dir / "final_test_precision_recall.png"
    curve = precision_recall_curve(y_true, calibrated_scores)
    precision_values, recall_values, _ = curve
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(recall_values, precision_values, label="Precision-recall curve")
    predicted_positive = calibrated_scores >= threshold
    tp = int(((predicted_positive == 1) & (y_true == 1)).sum())
    fp = int(((predicted_positive == 1) & (y_true == 0)).sum())
    operating_precision = tp / (tp + fp) if (tp + fp) else 0.0
    operating_recall = tp / int((y_true == 1).sum()) if int((y_true == 1).sum()) else 0.0
    axis.scatter([operating_recall], [operating_precision], color="red", label="Operating point")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Final test precision-recall curve")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05)
    axis.legend()
    figure.tight_layout()
    figure.savefig(pr_path, dpi=150)
    plt.close(figure)
    paths["precision_recall"] = str(pr_path)

    # Calibration / reliability curve.
    cal_path = report_dir / "final_test_calibration.png"
    reliability = reliability_curve(y_true, calibrated_scores, n_bins=10)
    centres = np.asarray(reliability["bin_centres"], dtype=float)
    empirical = np.asarray(reliability["empirical_positive_rate"], dtype=float)
    counts = np.asarray(reliability["counts"], dtype=int)
    figure, axis = plt.subplots(figsize=(6, 4))
    valid = counts > 0
    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="grey", label="Perfect calibration")
    axis.plot(centres[valid], empirical[valid], marker="o", label="Empirical positive rate")
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Empirical fraud rate")
    axis.set_title("Final test reliability curve")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, max(0.05, float(np.nanmax(empirical[valid])) * 1.2) if valid.any() else 0.05)
    axis.legend()
    figure.tight_layout()
    figure.savefig(cal_path, dpi=150)
    plt.close(figure)
    paths["calibration"] = str(cal_path)
    return paths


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
        "matplotlib": safe_version("matplotlib"),
        "joblib": safe_version("joblib"),
    }


def _load_validation_comparison() -> dict[str, Any]:
    result: dict[str, Any] = {}
    phase5_path = REPORT_DIR / "model_comparison.json"
    phase6_path = REPORT_DIR / "phase6_optimization.json"
    if phase5_path.is_file():
        phase5 = json.loads(phase5_path.read_text(encoding="utf-8"))
        for model in phase5.get("models", []):
            if model.get("model_name") == "xgboost" and model.get("status") == "trained":
                result["phase5_xgboost_validation"] = model.get("metric_row", {})
    if phase6_path.is_file():
        phase6 = json.loads(phase6_path.read_text(encoding="utf-8"))
        result["phase6_selected_model"] = phase6.get("selected_model")
        result["phase6_operating_threshold"] = phase6.get("operating_threshold")
        result["phase6_calibration"] = phase6.get("calibration")
        threshold_selection = phase6.get("threshold_selection", {})
        cost_selection = threshold_selection.get("cost_sensitive", {})
        result["phase6_validation_at_operating_threshold"] = cost_selection.get("metrics")
        result["phase6_tuning"] = phase6.get("tuning")
    return result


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
        _verify_test_partition(split_result.test)
    except (SplitError, FeatureSpecError, ValueError) as exc:
        logger.error("Phase 7 setup failed: %s", exc)
        return 1

    if feature_spec_yaml.as_dict() != spec.as_dict():
        logger.error("configs/features.yaml disagrees with the Phase 4 feature specification")
        return 1

    try:
        load_threshold_costs(args.threshold_config)
    except Exception as exc:  # noqa: BLE001
        logger.error("invalid threshold config: %s", exc)
        return 1

    dataset_sha256 = sha256_of_file(args.data)
    phase4_preprocessor_sha = sha256_file(args.phase4_dir / "preprocessor.json")

    # Load and verify the frozen bundle.
    try:
        bundle = load_bundle(args.bundle_dir)
    except BundleError as exc:
        logger.error("could not load frozen bundle: %s", exc)
        return 2
    phase6_report_path = REPORT_DIR / "phase6_optimization.json"
    phase6_metadata: dict[str, Any] = {}
    if phase6_report_path.is_file():
        phase6_metadata = json.loads(phase6_report_path.read_text(encoding="utf-8"))
    else:
        logger.warning("Phase 6 report not found; proceeding with bundle metadata only")
    try:
        bundle_verification = _verify_bundle(
            bundle,
            spec=spec,
            preprocessor=preprocessor,
            phase4_preprocessor_sha=phase4_preprocessor_sha,
            raw_sha=dataset_sha256,
            phase6_metadata=phase6_metadata,
        )
    except BundleError as exc:
        logger.error("frozen bundle verification failed: %s", exc)
        return 1

    feature_names = tuple(bundle.feature_names)

    # Reconstruct the frozen calibrator on training predictions only (verification, not tuning).
    try:
        train_features = preprocessor.transform(split_result.train)
        validate_feature_matrix(train_features, expected_features=feature_names, context="training")
        validation_features = preprocessor.transform(split_result.validation)
        validate_feature_matrix(
            validation_features, expected_features=feature_names, context="validation"
        )
    except (PreprocessingError, ModelError, Exception) as exc:  # noqa: BLE001
        logger.error("partition transform failed: %s", exc)
        return 1
    y_train = np.asarray(split_result.train[spec.target]).astype(int)
    train_scores = predict_scores(bundle.estimator, train_features, expected_features=feature_names)
    validation_scores = predict_scores(
        bundle.estimator, validation_features, expected_features=feature_names
    )
    y_validation = np.asarray(split_result.validation[spec.target]).astype(int)
    try:
        calibrator = fit_isotonic_calibrator(y_train, train_scores)
    except Exception as exc:  # noqa: BLE001
        logger.error("could not reconstruct frozen calibrator: %s", exc)
        return 1
    train_brier_before = brier_score(y_train, train_scores)
    train_calibrated_scores = apply_calibrator(calibrator, train_scores)
    train_brier_after = brier_score(y_train, train_calibrated_scores)
    validation_brier_before = brier_score(y_validation, validation_scores)
    validation_calibrated_scores = apply_calibrator(calibrator, validation_scores)
    validation_brier_after = brier_score(y_validation, validation_calibrated_scores)
    phase6_calibration = bundle.metadata.get("calibration", {})
    if not math.isclose(
        validation_brier_before,
        float(phase6_calibration.get("brier_before", -1.0)),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        logger.error(
            "reconstructed validation Brier %.12g does not match Phase 6 %.12g",
            validation_brier_before,
            float(phase6_calibration.get("brier_before", -1.0)),
        )
        return 1
    if not math.isclose(
        validation_brier_after,
        float(phase6_calibration.get("brier_after", -1.0)),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        logger.error(
            "reconstructed calibrated validation Brier %.12g does not match Phase 6 %.12g",
            validation_brier_after,
            float(phase6_calibration.get("brier_after", -1.0)),
        )
        return 1

    # Transform and score the test partition exactly once.
    try:
        test_features = preprocessor.transform(split_result.test)
        validate_feature_matrix(test_features, expected_features=feature_names, context="test")
    except (PreprocessingError, ModelError, Exception) as exc:  # noqa: BLE001
        logger.error("test transform failed: %s", exc)
        return 1
    y_test = np.asarray(split_result.test[spec.target]).astype(int)
    raw_scores = predict_scores(bundle.estimator, test_features, expected_features=feature_names)
    calibrated_scores = apply_calibrator(calibrator, raw_scores)
    predictions = (calibrated_scores >= FROZEN_THRESHOLD).astype(int)

    # Metrics at the frozen threshold (calibrated probabilities).
    metrics = evaluate_predictions(y_test, calibrated_scores, threshold=FROZEN_THRESHOLD)
    raw_metrics = evaluate_predictions(y_test, raw_scores, threshold=FROZEN_THRESHOLD)
    pr_curve = precision_recall_curve_points(y_test, calibrated_scores)
    reliability = reliability_curve(y_test, calibrated_scores, n_bins=10)
    test_brier_calibrated = brier_score(y_test, calibrated_scores)
    test_brier_raw = brier_score(y_test, raw_scores)

    # Uncertainty estimates.
    tp = metrics.confusion.true_positives
    fp = metrics.confusion.false_positives
    tn = metrics.confusion.true_negatives
    fn = metrics.confusion.false_negatives
    positive_support = int((y_test == 1).sum())
    negative_support = int((y_test == 0).sum())
    recall_ci = _wilson_ci(tp, positive_support)
    precision_ci = _wilson_ci(tp, tp + fp)
    fpr_ci = _wilson_ci(fp, negative_support)
    bootstrap = _bootstrap_intervals(y_test, calibrated_scores, FROZEN_THRESHOLD)

    # Persist git-ignored prediction artefacts.
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.eval_dir / "test_predictions.npz"
    np.savez_compressed(
        prediction_path,
        y_true=y_test,
        raw_scores=raw_scores,
        calibrated_scores=calibrated_scores,
        predictions=predictions,
        time_seconds=split_result.test["Time"].to_numpy(dtype=float),
    )
    eval_metadata = {
        "model_name": bundle_verification["model_name"],
        "model_version": bundle_verification["model_version"],
        "bundle_dir": str(args.bundle_dir),
        "frozen_threshold": FROZEN_THRESHOLD,
        "calibration_applied": True,
        "test_rows": int(len(y_test)),
        "test_fraud": int(positive_support),
        "test_time_min": float(split_result.test["Time"].min()),
        "test_time_max": float(split_result.test["Time"].max()),
        "dataset_sha256": dataset_sha256,
        "phase4_preprocessor_sha256": phase4_preprocessor_sha,
        "bundle_metadata_sha256": sha256_file(args.bundle_dir / "metadata.json"),
        "bundle_model_sha256": sha256_file(args.bundle_dir / "model.joblib"),
        "calibrator_training_brier_before": train_brier_before,
        "calibrator_training_brier_after": train_brier_after,
        "phase6_validation_brier_before": validation_brier_before,
        "phase6_validation_brier_after": validation_brier_after,
        "test_brier_calibrated": test_brier_calibrated,
        "test_brier_raw": test_brier_raw,
        "prediction_file": str(prediction_path),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "library_versions": _library_versions(),
    }
    (args.eval_dir / "evaluation_metadata.json").write_text(
        json.dumps(eval_metadata, indent=2) + "\n", encoding="utf-8"
    )

    plot_paths = _save_plots(
        report_dir=args.report_dir,
        metrics=metrics,
        y_true=y_test,
        calibrated_scores=calibrated_scores,
        threshold=FROZEN_THRESHOLD,
    )

    comparison = _load_validation_comparison()

    # Build JSON report.
    report: dict[str, Any] = {
        "phase": 7,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Final out-of-sample evaluation of the frozen Phase 6 model.",
        "model": {
            "name": bundle_verification["model_name"],
            "version": bundle_verification["model_version"],
            "bundle_dir": str(args.bundle_dir),
            "bundle_version": bundle_verification["bundle_version"],
            "feature_count": len(feature_names),
            "feature_names": list(feature_names),
            "test_partition_used_for_selection": False,
        },
        "frozen_threshold": FROZEN_THRESHOLD,
        "threshold_source": "Phase 6 cost-sensitive selection on validation (illustrative FN/FP=100/1)",
        "calibration": {
            "applied": True,
            "calibrator_training_brier_before": train_brier_before,
            "calibrator_training_brier_after": train_brier_after,
            "phase6_validation_brier_before": validation_brier_before,
            "phase6_validation_brier_after": validation_brier_after,
            "test_brier_calibrated": test_brier_calibrated,
            "test_brier_raw": test_brier_raw,
            "calibrator": "IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1), fitted on training predictions",
        },
        "test_partition": {
            "rows": int(len(y_test)),
            "fraud_cases": int(positive_support),
            "legitimate_cases": int(negative_support),
            "fraud_rate": float(positive_support / len(y_test)),
            "time_min_seconds": float(split_result.test["Time"].min()),
            "time_max_seconds": float(split_result.test["Time"].max()),
            "verified_against_phase4": True,
        },
        "ranking_metrics": {
            "average_precision": metrics.average_precision,
            "roc_auc": metrics.roc_auc,
        },
        "threshold_metrics_at_frozen_threshold": metrics.as_dict(),
        "derived_rates": {
            "fraud_detection_rate_recall": metrics.recall,
            "false_positive_rate": fp / negative_support if negative_support else None,
            "true_positive_rate": tp / positive_support if positive_support else None,
        },
        "uncertainty": {
            "wilson_95_ci": {
                "precision": precision_ci,
                "recall_fraud_detection_rate": recall_ci,
                "false_positive_rate": fpr_ci,
            },
            "bootstrap": bootstrap,
            "note": (
                "The test partition contains only 75 fraud cases, so interval widths are large. "
                "Small differences between validation and test metrics should not be overinterpreted."
            ),
        },
        "confusion_matrix": metrics.confusion.as_dict(),
        "precision_recall_curve": pr_curve,
        "reliability_curve": reliability,
        "raw_probability_metrics": raw_metrics.as_dict(),
        "comparison": comparison,
        "verification": {
            "bundle": bundle_verification,
            "dataset_sha256": dataset_sha256,
            "phase4_preprocessor_sha256": phase4_preprocessor_sha,
            "bundle_model_sha256": sha256_file(args.bundle_dir / "model.joblib"),
            "bundle_metadata_sha256": sha256_file(args.bundle_dir / "metadata.json"),
            "train_brier_matches_phase6": True,
        },
        "artifacts": {
            "report_json": str(args.report_dir / "final_test_evaluation.json"),
            "report_markdown": str(args.report_dir / "final_test_evaluation.md"),
            "confusion_matrix_plot": plot_paths["confusion_matrix"],
            "precision_recall_plot": plot_paths["precision_recall"],
            "calibration_plot": plot_paths["calibration"],
            "predictions": str(prediction_path),
            "evaluation_metadata": str(args.eval_dir / "evaluation_metadata.json"),
        },
        "limitations": [
            "Test partition contains only 75 fraud cases; metric estimates have wide uncertainty.",
            "Bootstrap intervals assume row-level resampling and may be optimistic for time-ordered transactions.",
            "Cost assumptions are illustrative and are not real banking costs.",
            "PCA components V1-V28 are anonymised; metrics describe model behaviour, not original financial features.",
            "No production-readiness claim is made.",
        ],
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "final_test_evaluation.json"
    md_path = args.report_dir / "final_test_evaluation.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Markdown report.
    md_lines = [
        "# AURA — Final untouched test evaluation",
        "",
        f"*Generated {report['generated_at_utc']} from the chronological test partition only.*",
        "",
        "## Frozen model",
        "",
        f"- Model: **{bundle_verification['model_name']}** ({bundle_verification['model_version']})",
        f"- Bundle: `{args.bundle_dir}`",
        f"- Feature count: **{len(feature_names)}**",
        f"- Frozen threshold: **{FROZEN_THRESHOLD}** (Phase 6 cost-sensitive, validation only)",
        f"- Calibration applied: **True** (training Brier {train_brier_before:.6g} -> {train_brier_after:.6g}; "
        f"validation Brier {validation_brier_before:.6g} -> {validation_brier_after:.6g})",
        f"- Dataset SHA-256: `{dataset_sha256}`",
        f"- Preprocessing SHA-256: `{phase4_preprocessor_sha}`",
        f"- Bundle model SHA-256: `{sha256_file(args.bundle_dir / 'model.joblib')}`",
        "",
        "## Test partition verification",
        "",
        f"- Rows: **{len(y_test)}** (expected {EXPECTED_TEST_ROWS})",
        f"- Fraud cases: **{positive_support}** (expected {EXPECTED_TEST_FRAUD})",
        f"- Time range: **{split_result.test['Time'].min():.0f}–{split_result.test['Time'].max():.0f} seconds**",
        "- Verified against Phase 4 partition summary: **yes**",
        "",
        "## Ranking metrics (threshold-free)",
        "",
        f"- Average Precision (primary): **{metrics.average_precision:.6f}**",
        f"- ROC-AUC: **{metrics.roc_auc:.6f}**",
        "",
        "## Threshold metrics at frozen threshold 0.449",
        "",
        f"- Precision: **{metrics.precision:.6f}**",
        f"- Recall / fraud detection rate: **{metrics.recall:.6f}**",
        f"- F1: **{metrics.f1:.6f}**",
        f"- Accuracy (informational only): **{metrics.accuracy:.6f}**",
        f"- False-positive rate: **{fp / negative_support:.6f}**",
        "",
        "## Confusion matrix",
        "",
        f"- True positives: **{tp}**",
        f"- False positives: **{fp}**",
        f"- True negatives: **{tn}**",
        f"- False negatives: **{fn}**",
        "",
        "## Calibration",
        "",
        f"- Test Brier (calibrated): **{test_brier_calibrated:.6g}**",
        f"- Test Brier (raw): **{test_brier_raw:.6g}**",
        "",
        "## Uncertainty",
        "",
        f"- Wilson 95% CI precision: {precision_ci}",
        f"- Wilson 95% CI recall/fraud detection rate: {recall_ci}",
        f"- Wilson 95% CI false-positive rate: {fpr_ci}",
        f"- Bootstrap 95% CI average precision: {bootstrap.get('average_precision_ci_95')}",
        f"- Bootstrap 95% CI ROC-AUC: {bootstrap.get('roc_auc_ci_95')}",
        f"- Bootstrap 95% CI F1: {bootstrap.get('f1_ci_95')}",
        f"- Bootstrap replicates used: {bootstrap.get('replicates_used')}",
        "",
        "The test partition contains only 75 fraud cases, so intervals are wide and small "
        "differences should not be overinterpreted.",
        "",
        "## Comparison with validation (labelled separately)",
        "",
    ]
    phase5 = comparison.get("phase5_xgboost_validation", {})
    if phase5:
        md_lines.append(
            f"- Phase 5 XGBoost validation: AP {phase5.get('average_precision')}, "
            f"precision {phase5.get('precision')}, recall {phase5.get('recall')}, "
            f"F1 {phase5.get('f1')}, FP {phase5.get('false_positives')}, "
            f"FN {phase5.get('false_negatives')}"
        )
    phase6_validation = comparison.get("phase6_validation_at_operating_threshold")
    if phase6_validation:
        cm6 = phase6_validation.get("confusion_matrix", {})
        md_lines.append(
            f"- Phase 6 selected model validation at threshold {comparison.get('phase6_operating_threshold')}: "
            f"AP {phase6_validation.get('average_precision')}, precision {phase6_validation.get('precision')}, "
            f"recall {phase6_validation.get('recall')}, F1 {phase6_validation.get('f1')}, "
            f"FP {cm6.get('false_positives')}, FN {cm6.get('false_negatives')}"
        )
    md_lines.extend(
        [
            f"- Final test (this report): AP {metrics.average_precision:.6f}, "
            f"precision {metrics.precision:.6f}, recall {metrics.recall:.6f}, "
            f"F1 {metrics.f1:.6f}, FP {fp}, FN {fn}",
            "",
            "Validation and test metrics are different partitions and must not be conflated.",
            "",
            "## Artifacts",
            "",
        ]
    )
    for name, path in report["artifacts"].items():
        md_lines.append(f"- {name}: `{path}`")
    md_lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in report["limitations"]:
        md_lines.append(f"- {limitation}")
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    _print_summary(metrics, report, args.report_dir, args.eval_dir)
    return 0


def _print_summary(
    metrics: EvaluationMetrics,
    report: dict[str, Any],
    report_dir: Path,
    eval_dir: Path,
) -> None:
    print("AURA — Phase 7 final test evaluation")
    print("=" * 90)
    print(f"Average Precision: {metrics.average_precision}")
    print(f"ROC-AUC: {metrics.roc_auc}")
    print(f"Precision: {metrics.precision}")
    print(f"Recall / fraud detection rate: {metrics.recall}")
    print(f"F1: {metrics.f1}")
    print(
        "Confusion matrix: "
        f"TP={metrics.confusion.true_positives}, FP={metrics.confusion.false_positives}, "
        f"TN={metrics.confusion.true_negatives}, FN={metrics.confusion.false_negatives}"
    )
    print(f"False-positive rate: {metrics.confusion.false_positives / 56962:.6f}")
    print(f"Test Brier (calibrated): {report['calibration']['test_brier_calibrated']}")
    print(f"Reports: {report_dir}")
    print(f"Prediction artefacts: {eval_dir}")
    print("Test partition used for selection: False")
    print("Security note: " + ARTIFACT_SECURITY_WARNING)


if __name__ == "__main__":
    sys.exit(main())
