"""Tests for the Phase 4 pipeline entry point (``scripts/build_features.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from scripts import build_features

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_CONFIG = REPO_ROOT / "configs" / "split.yaml"
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


def _write_dataset(frame: pd.DataFrame, directory: Path) -> Path:
    path = directory / "creditcard.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.unit
def test_pipeline_writes_spec_summary_and_partitions(tmp_path: Path, make_transactions) -> None:
    frame = make_transactions(rows=60, fraud_rows=6)
    data_path = _write_dataset(frame, tmp_path)
    output_dir = tmp_path / "phase4"

    exit_code = build_features.main(
        [
            "--data",
            str(data_path),
            "--split-config",
            str(SPLIT_CONFIG),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--output-dir",
            str(output_dir),
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    summary = json.loads((output_dir / "partition_summary.json").read_text(encoding="utf-8"))
    partitions = summary["split"]["partitions"]
    assert [partition["partition"] for partition in partitions] == [
        "train",
        "validation",
        "test",
    ]
    assert sum(partition["rows"] for partition in partitions) == len(frame)
    assert sum(partition["fraud_rows"] for partition in partitions) == 6
    assert summary["duplicates"]["policy"] == "duplicates_preserved_reported"

    spec = json.loads((output_dir / "feature_spec.json").read_text(encoding="utf-8"))
    assert spec["feature_count"] == 31
    assert spec["target"] == "Class"
    assert "Class" not in spec["feature_names"]
    assert "Time" not in spec["feature_names"]
    assert "Amount" not in spec["feature_names"]

    preprocessor = json.loads((output_dir / "preprocessor.json").read_text(encoding="utf-8"))
    assert preprocessor["fitted_rows"] == partitions[0]["rows"]
    assert preprocessor["amount_scaler"]["std"] > 0

    exported = pd.read_csv(output_dir / "train.csv.gz")
    assert exported.columns[0] == "row_id"
    assert "Class" in exported.columns and "Time" in exported.columns
    assert set(spec["feature_names"]) <= set(exported.columns)
    assert len(exported) == partitions[0]["rows"]


@pytest.mark.unit
def test_no_partitions_flag_writes_metadata_only(tmp_path: Path, make_transactions) -> None:
    data_path = _write_dataset(make_transactions(rows=40), tmp_path)
    output_dir = tmp_path / "metadata-only"

    exit_code = build_features.main(
        [
            "--data",
            str(data_path),
            "--split-config",
            str(SPLIT_CONFIG),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--output-dir",
            str(output_dir),
            "--no-partitions",
            "--log-level",
            "ERROR",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "partition_summary.json").is_file()
    assert (output_dir / "preprocessor.json").is_file()
    assert not list(output_dir.glob("*.csv.gz"))


@pytest.mark.unit
def test_missing_dataset_returns_exit_code_two(tmp_path: Path) -> None:
    exit_code = build_features.main(
        ["--data", str(tmp_path / "absent.csv"), "--log-level", "ERROR"]
    )
    assert exit_code == 2


@pytest.mark.unit
def test_invalid_split_config_returns_exit_code_one(tmp_path: Path, make_transactions) -> None:
    data_path = _write_dataset(make_transactions(rows=40), tmp_path)
    bad_config = tmp_path / "split.yaml"
    bad_config.write_text(
        "fractions:\n  train: 0.9\n  validation: 0.9\n  test: 0.2\n", encoding="utf-8"
    )

    exit_code = build_features.main(
        [
            "--data",
            str(data_path),
            "--split-config",
            str(bad_config),
            "--feature-config",
            str(FEATURE_CONFIG),
            "--output-dir",
            str(tmp_path / "out"),
            "--no-partitions",
            "--log-level",
            "ERROR",
        ]
    )
    assert exit_code == 1
