"""Tests for scripts/train_models.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from scripts import build_features, train_models

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_CONFIG = REPO_ROOT / "configs" / "split.yaml"
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"
MODELS_CONFIG = REPO_ROOT / "configs" / "models.yaml"


def _write_dataset(frame: pd.DataFrame, directory: Path) -> Path:
    path = directory / "creditcard.csv"
    frame.to_csv(path, index=False)
    return path


def _build_phase4(frame: pd.DataFrame, tmp_path: Path) -> Path:
    data_path = _write_dataset(frame, tmp_path)
    phase4_dir = tmp_path / "phase4"
    exit_code = build_features.main(
        [
            "--data",
            str(data_path),
            "--split-config",
            str(SPLIT_CONFIG),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--output-dir",
            str(phase4_dir),
            "--no-partitions",
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 0
    return phase4_dir


@pytest.mark.unit
def test_missing_phase4_artifacts_returns_exit_code_two(tmp_path: Path, make_transactions) -> None:
    frame = make_transactions(rows=60, fraud_rows=0)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    data_path = _write_dataset(frame, tmp_path)
    exit_code = train_models.main(
        [
            "--data",
            str(data_path),
            "--phase4-dir",
            str(tmp_path / "missing"),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 2


@pytest.mark.unit
def test_pipeline_trains_and_writes_report(tmp_path: Path, make_transactions) -> None:
    frame = make_transactions(rows=120, fraud_rows=0)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    phase4_dir = _build_phase4(frame, tmp_path)
    data_path = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"

    exit_code = train_models.main(
        [
            "--data",
            str(data_path),
            "--phase4-dir",
            str(phase4_dir),
            "--split-config",
            str(SPLIT_CONFIG),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--models-config",
            str(MODELS_CONFIG),
            "--output-dir",
            str(output_dir),
            "--report-dir",
            str(report_dir),
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    payload = json.loads((report_dir / "model_comparison.json").read_text(encoding="utf-8"))
    assert payload["test_partition_used"] is False
    assert payload["best_model"] in {"logistic_regression", "random_forest", "xgboost"}
    trained = [m for m in payload["models"] if m["status"] == "trained"]
    assert len(trained) >= 2
    for model in trained:
        assert model["validation_metrics"]["threshold"] == 0.5
        assert "average_precision" in model["validation_metrics"]
        bundle_dir = Path(model["artifact_dir"])
        assert (bundle_dir / "model.joblib").is_file()
        assert (bundle_dir / "metadata.json").is_file()
    assert (report_dir / "model_comparison.md").is_file()


@pytest.mark.unit
def test_model_subset_and_missing_dataset(tmp_path: Path, make_transactions) -> None:
    frame = make_transactions(rows=100, fraud_rows=0)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    phase4_dir = _build_phase4(frame, tmp_path)
    data_path = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"

    exit_code = train_models.main(
        [
            "--data",
            str(data_path),
            "--phase4-dir",
            str(phase4_dir),
            "--split-config",
            str(SPLIT_CONFIG),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--models-config",
            str(MODELS_CONFIG),
            "--models",
            "logistic_regression",
            "--output-dir",
            str(output_dir),
            "--report-dir",
            str(report_dir),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 0
    payload = json.loads((report_dir / "model_comparison.json").read_text(encoding="utf-8"))
    assert [m["model_name"] for m in payload["models"] if m["status"] == "trained"] == [
        "logistic_regression"
    ]

    exit_code = train_models.main(
        [
            "--data",
            str(tmp_path / "absent.csv"),
            "--phase4-dir",
            str(phase4_dir),
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 2
