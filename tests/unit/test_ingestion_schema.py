"""Tests for the ingestion schema contract."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ingestion.schema import (
    AMOUNT_COLUMN,
    EXPECTED_COLUMN_COUNT,
    EXPECTED_COLUMNS,
    LABEL_COLUMN,
    NUMERIC_COLUMNS,
    PCA_COLUMNS,
    TIME_COLUMN,
    check_schema,
    column_dtypes,
    schema_contract,
)


@pytest.mark.unit
def test_contract_declares_31_columns_in_canonical_order() -> None:
    assert EXPECTED_COLUMN_COUNT == 31
    assert len(EXPECTED_COLUMNS) == 31
    assert EXPECTED_COLUMNS[0] == TIME_COLUMN
    assert EXPECTED_COLUMNS[-2:] == (AMOUNT_COLUMN, LABEL_COLUMN)
    assert tuple(f"V{index}" for index in range(1, 29)) == PCA_COLUMNS
    assert LABEL_COLUMN not in NUMERIC_COLUMNS


@pytest.mark.unit
def test_check_schema_accepts_a_conforming_frame(transactions: pd.DataFrame) -> None:
    result = check_schema(transactions)
    assert result.ok
    assert result.missing_columns == ()
    assert result.unexpected_columns == ()
    assert result.as_dict()["ok"] is True


@pytest.mark.unit
def test_check_schema_reports_missing_and_unexpected_columns(transactions: pd.DataFrame) -> None:
    altered = transactions.drop(columns=["V28"])
    altered["Extra"] = 1.0

    result = check_schema(altered)
    assert result.missing_columns == ("V28",)
    assert result.unexpected_columns == ("Extra",)
    assert not result.ok


@pytest.mark.unit
def test_check_schema_flags_non_numeric_columns(transactions: pd.DataFrame) -> None:
    altered = transactions.copy()
    altered["V1"] = altered["V1"].astype(object)
    altered.loc[0, "V1"] = "not-a-number"

    result = check_schema(altered)
    assert not result.ok
    assert any(issue.startswith("V1:") for issue in result.dtype_issues)


@pytest.mark.unit
def test_column_dtypes_and_contract_are_serialisable(transactions: pd.DataFrame) -> None:
    dtypes = column_dtypes(transactions)
    assert dtypes["Time"] in {"int64", "Int64"}
    assert set(dtypes) == set(EXPECTED_COLUMNS)

    contract = schema_contract()
    assert contract["expected_column_count"] == 31
    assert contract["label_domain"] == [0, 1]
    assert contract["columns"] == list(EXPECTED_COLUMNS)
