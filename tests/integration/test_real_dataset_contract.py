"""Contract test against the real dataset, when the user has placed it on disk.

The test skips (never fails) when ``data/raw/creditcard.csv`` is absent, so CI and fresh
clones stay green without Kaggle credentials. When the file is present it validates every
documented rule and builds the manifest, which is exactly what Phase 2 promises.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.loader import load_raw_transactions
from src.ingestion.manifest import build_manifest
from src.ingestion.schema import EXPECTED_COLUMN_COUNT
from src.ingestion.validator import validate_transactions

DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "creditcard.csv"


@pytest.mark.integration
@pytest.mark.slow
def test_real_dataset_satisfies_the_contract() -> None:
    if not DATASET_PATH.is_file():
        pytest.skip(f"real dataset not available at {DATASET_PATH}")

    frame = load_raw_transactions(DATASET_PATH)
    validation = validate_transactions(frame)
    manifest = build_manifest(frame, DATASET_PATH)

    blocking = [(issue.code, issue.message) for issue in validation.errors]
    assert blocking == [], f"real dataset failed validation: {blocking}"
    assert manifest.columns == EXPECTED_COLUMN_COUNT
    assert manifest.rows > 0
    assert manifest.fraud_count > 0
    assert 0.0 < manifest.fraud_percentage < 100.0
    assert manifest.missing_value_total == 0
    assert manifest.sha256
