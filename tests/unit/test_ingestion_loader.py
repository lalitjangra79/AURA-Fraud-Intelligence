"""Tests for loading and fingerprinting the raw CSV."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.conftest import write_transactions_csv

from src.ingestion.loader import (
    DatasetNotFoundError,
    DatasetReadError,
    fingerprint_file,
    load_raw_transactions,
    sha256_of_file,
)


@pytest.mark.unit
def test_load_raw_transactions_returns_the_file_unmodified(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    csv_path = write_transactions_csv(transactions, tmp_path / "creditcard.csv")

    frame = load_raw_transactions(csv_path)

    assert frame.shape == (10, 31)
    assert list(frame.columns) == list(transactions.columns)
    pd.testing.assert_frame_equal(frame, transactions)


@pytest.mark.unit
def test_load_raw_transactions_supports_nrows(transactions: pd.DataFrame, tmp_path: Path) -> None:
    csv_path = write_transactions_csv(transactions, tmp_path / "creditcard.csv")
    frame = load_raw_transactions(csv_path, nrows=3)
    assert frame.shape == (3, 31)


@pytest.mark.unit
def test_sha256_matches_hashlib_and_detects_content_changes(tmp_path: Path) -> None:
    path = tmp_path / "data.bin"
    path.write_bytes(b"aura-dataset-fixture")

    assert sha256_of_file(path) == hashlib.sha256(b"aura-dataset-fixture").hexdigest()

    fingerprint = fingerprint_file(path)
    assert fingerprint.size_bytes == path.stat().st_size
    assert fingerprint.sha256 == sha256_of_file(path)
    assert fingerprint.as_dict()["file_name"] == "data.bin"

    path.write_bytes(b"changed")
    assert fingerprint_file(path).sha256 != fingerprint.sha256


@pytest.mark.unit
def test_missing_file_raises_actionable_error(tmp_path: Path) -> None:
    missing = tmp_path / "creditcard.csv"
    with pytest.raises(DatasetNotFoundError, match="not found"):
        load_raw_transactions(missing)
    with pytest.raises(DatasetNotFoundError):
        sha256_of_file(missing)


@pytest.mark.unit
def test_empty_file_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "creditcard.csv"
    empty.write_bytes(b"")
    with pytest.raises(DatasetReadError, match="empty"):
        load_raw_transactions(empty)


@pytest.mark.unit
def test_corrupted_csv_is_rejected(tmp_path: Path) -> None:
    corrupted = tmp_path / "creditcard.csv"
    corrupted.write_text("Time,V1\n0,1\n1,2,3,4,5\n", encoding="utf-8")
    with pytest.raises(DatasetReadError, match="not a valid CSV"):
        load_raw_transactions(corrupted)


@pytest.mark.unit
def test_header_only_file_raises_empty_data_error(tmp_path: Path) -> None:
    header_only = tmp_path / "creditcard.csv"
    header_only.write_text("", encoding="utf-8")
    with pytest.raises(DatasetReadError):
        load_raw_transactions(header_only)
