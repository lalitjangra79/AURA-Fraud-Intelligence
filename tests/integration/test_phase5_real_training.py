"""Integration test: real Phase 5 training (skips without the dataset)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts import train_models

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "creditcard.csv"
PHASE4_DIR = REPO_ROOT / "data" / "processed" / "phase4"


@pytest.mark.integration
@pytest.mark.slow
def test_real_phase5_training(tmp_path: Path) -> None:
    if not DATA_PATH.is_file() or not (PHASE4_DIR / "feature_spec.json").is_file():
        pytest.skip("real dataset or Phase 4 artefacts are not available")

    output_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    exit_code = train_models.main(
        [
            "--data",
            str(DATA_PATH),
            "--phase4-dir",
            str(PHASE4_DIR),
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
    assert len([m for m in payload["models"] if m["status"] == "trained"]) >= 2
