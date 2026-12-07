"""Tests for dataset manifest generation and persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.conftest import write_transactions_csv

from src.ingestion.loader import sha256_of_file
from src.ingestion.manifest import build_manifest, write_manifest
from src.ingestion.schema import DATASET_NAME, DATASET_URL, EXPECTED_COLUMNS

GENERATED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@pytest.mark.unit
def test_manifest_describes_the_file_and_its_contents(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    csv_path = write_transactions_csv(transactions, tmp_path / "creditcard.csv")

    manifest = build_manifest(transactions, csv_path, generated_at=GENERATED_AT)

    assert manifest.dataset_name == DATASET_NAME
    assert manifest.dataset_source == DATASET_URL
    assert manifest.file_name == "creditcard.csv"
    assert manifest.file_size_bytes == csv_path.stat().st_size
    assert manifest.sha256 == sha256_of_file(csv_path)
    assert manifest.rows == 10
    assert manifest.columns == 31
    assert manifest.column_names == EXPECTED_COLUMNS
    assert set(manifest.column_dtypes) == set(EXPECTED_COLUMNS)
    assert manifest.duplicate_rows == 0
    assert manifest.missing_value_total == 0
    assert manifest.fraud_count == 2
    assert manifest.legitimate_count == 8
    assert manifest.fraud_percentage == pytest.approx(20.0)
    assert manifest.time_min_seconds == 0.0
    assert manifest.time_max_seconds == 540.0
    assert manifest.time_span_seconds == 540.0
    assert manifest.time_span_hours == pytest.approx(0.15)
    assert manifest.generated_at_utc == "2026-01-02T03:04:05+00:00"


@pytest.mark.unit
def test_manifest_reports_missing_and_duplicate_counts(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    frame = pd.concat([transactions, transactions.iloc[[0]]], ignore_index=True)
    frame.loc[5, "Amount"] = float("nan")
    csv_path = write_transactions_csv(frame, tmp_path / "creditcard.csv")

    manifest = build_manifest(frame, csv_path, generated_at=GENERATED_AT)

    assert manifest.duplicate_rows == 1
    assert manifest.missing_value_total == 1
    assert manifest.missing_value_counts["Amount"] == 1
    assert manifest.rows == 11


@pytest.mark.unit
def test_manifest_payload_is_valid_json_without_nan(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    frame = transactions.copy()
    frame.loc[0, "Amount"] = float("inf")
    csv_path = write_transactions_csv(frame, tmp_path / "creditcard.csv")

    payload = build_manifest(frame, csv_path, generated_at=GENERATED_AT).as_dict()
    encoded = json.dumps(payload, allow_nan=False)

    assert payload["labels"]["fraud"] == 2
    assert payload["shape"] == {"rows": 10, "columns": 31}
    assert payload["duplicates"] == {"duplicate_rows": 0}
    assert payload["columns"]["pca_columns"][0] == "V1"
    assert '"span_hours"' in encoded


@pytest.mark.unit
def test_write_manifest_creates_parents_and_round_trips(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    csv_path = write_transactions_csv(transactions, tmp_path / "creditcard.csv")
    manifest = build_manifest(transactions, csv_path, generated_at=GENERATED_AT)
    destination = tmp_path / "nested" / "processed" / "manifest.json"

    written = write_manifest(manifest, destination)

    assert written == destination
    reloaded = json.loads(destination.read_text(encoding="utf-8"))
    assert reloaded == manifest.as_dict()
