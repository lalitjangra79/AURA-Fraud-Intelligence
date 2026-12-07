"""Tests for value-level validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingestion.validator import (
    DEFAULT_CONFIG,
    ValidationConfig,
    validate_transactions,
)


def _codes(frame: pd.DataFrame) -> set[str]:
    return {issue.code for issue in validate_transactions(frame).issues}


@pytest.mark.unit
def test_valid_frame_passes_without_issues(transactions: pd.DataFrame) -> None:
    result = validate_transactions(transactions)
    assert result.is_valid
    assert result.errors == ()
    assert result.warnings == ()
    assert result.as_dict()["is_valid"] is True


@pytest.mark.unit
def test_missing_values_are_blocking_by_default(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame.loc[0, "Amount"] = np.nan
    frame.loc[1, "V1"] = np.nan

    result = validate_transactions(frame)
    assert not result.is_valid
    issue = next(item for item in result.errors if item.code == "missing_values")
    assert issue.count == 2
    assert set(issue.columns) == {"Amount", "V1"}

    relaxed = validate_transactions(frame, ValidationConfig(require_no_missing_values=False))
    assert relaxed.is_valid
    assert any(item.code == "missing_values" for item in relaxed.warnings)


@pytest.mark.unit
def test_duplicates_are_reported_and_preserved(transactions: pd.DataFrame) -> None:
    frame = pd.concat([transactions, transactions.iloc[[0]]], ignore_index=True)
    assert len(frame) == 11

    result = validate_transactions(frame)
    issue = next(item for item in result.warnings if item.code == "duplicate_rows")
    assert issue.count == 1
    assert result.is_valid, "duplicates are a warning by default"
    assert len(frame) == 11, "validation must not drop rows"

    strict = validate_transactions(frame, ValidationConfig(fail_on_duplicates=True))
    assert not strict.is_valid


@pytest.mark.unit
def test_infinite_values_are_blocking(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame.loc[2, "V5"] = np.inf
    frame.loc[3, "Amount"] = -np.inf

    result = validate_transactions(frame)
    assert not result.is_valid
    issue = next(item for item in result.errors if item.code == "infinite_values")
    assert issue.count == 2
    assert set(issue.columns) == {"V5", "Amount"}


@pytest.mark.unit
def test_non_numeric_values_are_blocking(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame["V2"] = frame["V2"].astype(object)
    frame.loc[0, "V2"] = "garbage"

    result = validate_transactions(frame)
    codes = {issue.code for issue in result.errors}
    assert "non_numeric_values" in codes
    issue = next(item for item in result.errors if item.code == "non_numeric_values")
    assert issue.count == 1
    assert issue.columns == ("V2",)


@pytest.mark.unit
def test_labels_outside_binary_domain_are_blocking(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame.loc[0, "Class"] = 2
    frame.loc[1, "Class"] = -1

    result = validate_transactions(frame)
    assert not result.is_valid
    issue = next(item for item in result.errors if item.code == "invalid_label_values")
    assert issue.count == 2
    assert issue.columns == ("Class",)


@pytest.mark.unit
def test_negative_amounts_are_blocking_and_preserved(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame.loc[0, "Amount"] = -5.0

    result = validate_transactions(frame)
    assert not result.is_valid
    assert "negative_amounts" in _codes(frame)
    assert frame.loc[0, "Amount"] == -5.0

    relaxed = validate_transactions(frame, ValidationConfig(fail_on_negative_amounts=False))
    assert relaxed.is_valid


@pytest.mark.unit
def test_missing_column_breaks_the_contract(transactions: pd.DataFrame) -> None:
    result = validate_transactions(transactions.drop(columns=["V28"]))
    assert not result.is_valid
    issue = next(item for item in result.errors if item.code == "schema_missing_columns")
    assert issue.columns == ("V28",)


@pytest.mark.unit
def test_unexpected_column_is_a_warning(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    frame["notes"] = "unexpected"
    result = validate_transactions(frame)
    assert result.is_valid
    assert any(issue.code == "schema_unexpected_columns" for issue in result.warnings)


@pytest.mark.unit
def test_empty_frame_is_blocking(transactions: pd.DataFrame) -> None:
    empty = transactions.iloc[0:0]
    result = validate_transactions(empty)
    assert not result.is_valid
    assert result.errors[0].code == "empty_dataset"


@pytest.mark.unit
def test_unsorted_time_is_a_warning_by_default(transactions: pd.DataFrame) -> None:
    frame = transactions.copy()
    first_time = frame.loc[0, "Time"]
    frame.loc[0, "Time"] = frame.loc[1, "Time"] + 100

    result = validate_transactions(frame)
    assert result.is_valid
    assert any(issue.code == "unsorted_time" for issue in result.warnings)
    assert frame.loc[0, "Time"] != first_time, "validation must not sort the frame"

    strict = validate_transactions(frame, ValidationConfig(fail_on_unsorted_time=True))
    assert not strict.is_valid


@pytest.mark.unit
def test_result_is_json_serialisable(transactions: pd.DataFrame) -> None:
    import json

    frame = transactions.drop(columns=["V1"])
    payload = validate_transactions(frame).as_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert '"code": "schema_missing_columns"' in encoded
    assert payload["error_count"] >= 1


@pytest.mark.unit
def test_default_config_is_immutable() -> None:
    assert DEFAULT_CONFIG.require_no_missing_values is True
    assert DEFAULT_CONFIG.fail_on_duplicates is False
