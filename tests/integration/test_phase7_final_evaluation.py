"""Integration test: final Phase 7 evaluation (skips without dataset)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from scripts import evaluate_test

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "creditcard.csv"
PHASE4_DIR = REPO_ROOT / "data" / "processed" / "phase4"
BUNDLE_DIR = REPO_ROOT / "artifacts" / "models" / "phase6_selected"


@pytest.mark.integration
@pytest.mark.slow
def test_phase7_final_evaluation(tmp_path: Path) -> None:
    if not DATA_PATH.is_file() or not (PHASE4_DIR / "feature_spec.json").is_file():
        pytest.skip("real dataset or Phase 4 artefacts are not available")
    if not (BUNDLE_DIR / "model.joblib").is_file():
        pytest.skip("Phase 6 selected bundle is not available")

    report_dir = tmp_path / "reports"
    eval_dir = tmp_path / "evaluation"
    exit_code = evaluate_test.main(
        [
            "--data",
            str(DATA_PATH),
            "--phase4-dir",
            str(PHASE4_DIR),
            "--bundle-dir",
            str(BUNDLE_DIR),
            "--report-dir",
            str(report_dir),
            "--eval-dir",
            str(eval_dir),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 0
    assert (report_dir / "final_test_evaluation.json").is_file()
    assert (report_dir / "final_test_evaluation.md").is_file()
    assert (report_dir / "final_test_confusion_matrix.png").is_file()
    assert (report_dir / "final_test_precision_recall.png").is_file()
    assert (report_dir / "final_test_calibration.png").is_file()
    assert (eval_dir / "test_predictions.npz").is_file()
    payload = json.loads((report_dir / "final_test_evaluation.json").read_text(encoding="utf-8"))
    assert payload["test_partition"]["rows"] == 56962
    assert payload["test_partition"]["fraud_cases"] == 75
    assert payload["frozen_threshold"] == 0.449
    assert (
        payload["confusion_matrix"]["true_positives"]
        + payload["confusion_matrix"]["false_negatives"]
        == 75
    )


@pytest.mark.integration
@pytest.mark.slow
def test_phase7_missing_bundle_returns_two(tmp_path: Path) -> None:
    if not DATA_PATH.is_file():
        pytest.skip("real dataset is not available")
    exit_code = evaluate_test.main(
        [
            "--data",
            str(DATA_PATH),
            "--phase4-dir",
            str(PHASE4_DIR),
            "--bundle-dir",
            str(tmp_path / "missing_bundle"),
            "--report-dir",
            str(tmp_path / "reports"),
            "--eval-dir",
            str(tmp_path / "evaluation"),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 2


@pytest.mark.integration
@pytest.mark.slow
def test_phase7_mismatched_threshold_returns_one(tmp_path: Path) -> None:
    if not DATA_PATH.is_file() or not (PHASE4_DIR / "feature_spec.json").is_file():
        pytest.skip("real dataset or Phase 4 artefacts are not available")
    if not (BUNDLE_DIR / "model.joblib").is_file():
        pytest.skip("Phase 6 selected bundle is not available")

    bundle_copy = tmp_path / "bundle"
    shutil.copytree(BUNDLE_DIR, bundle_copy)
    metadata_path = bundle_copy / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["selected_threshold"] = 0.123
    metadata["threshold_selection"]["operating_threshold"] = 0.123
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    exit_code = evaluate_test.main(
        [
            "--data",
            str(DATA_PATH),
            "--phase4-dir",
            str(PHASE4_DIR),
            "--bundle-dir",
            str(bundle_copy),
            "--report-dir",
            str(tmp_path / "reports"),
            "--eval-dir",
            str(tmp_path / "evaluation"),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 1
