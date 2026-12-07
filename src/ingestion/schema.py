"""Schema contract for the ULB Credit Card Fraud Detection dataset.

The raw dataset is a single CSV file with 31 numeric columns: ``Time`` (seconds since the
first transaction in the file), 28 anonymised PCA components ``V1..V28``, ``Amount`` and the
binary label ``Class`` (``1`` = fraud, ``0`` = legitimate).

This module is the single source of truth for column names, ordering and expected dtypes.
Validation code, the manifest builder and documentation all read the contract from here, so a
change to the dataset format is a one-file change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

DATASET_NAME: Final[str] = "ULB Credit Card Fraud Detection"
DATASET_SLUG: Final[str] = "mlg-ulb/creditcardfraud"
DATASET_URL: Final[str] = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
DATASET_CSV_NAME: Final[str] = "creditcard.csv"
SCHEMA_VERSION: Final[str] = "1"

TIME_COLUMN: Final[str] = "Time"
AMOUNT_COLUMN: Final[str] = "Amount"
LABEL_COLUMN: Final[str] = "Class"

PCA_COLUMNS: Final[tuple[str, ...]] = tuple(f"V{index}" for index in range(1, 29))
EXPECTED_COLUMNS: Final[tuple[str, ...]] = (
    TIME_COLUMN,
    *PCA_COLUMNS,
    AMOUNT_COLUMN,
    LABEL_COLUMN,
)
EXPECTED_COLUMN_COUNT: Final[int] = len(EXPECTED_COLUMNS)
EXPECTED_LABELS: Final[tuple[int, ...]] = (0, 1)

#: Every column except the label must be numeric.
NUMERIC_COLUMNS: Final[tuple[str, ...]] = tuple(
    column for column in EXPECTED_COLUMNS if column != LABEL_COLUMN
)


@dataclass(frozen=True)
class SchemaCheck:
    """Result of comparing a frame's columns and dtypes with the contract.

    Attributes:
        missing_columns: Expected columns that are absent from the frame.
        unexpected_columns: Columns present in the frame but not in the contract.
        dtype_issues: Human-readable messages, one per column with a non-numeric dtype.
    """

    missing_columns: tuple[str, ...] = ()
    unexpected_columns: tuple[str, ...] = ()
    dtype_issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the frame matches the contract exactly."""
        return not (self.missing_columns or self.unexpected_columns or self.dtype_issues)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the check."""
        return {
            "ok": self.ok,
            "missing_columns": list(self.missing_columns),
            "unexpected_columns": list(self.unexpected_columns),
            "dtype_issues": list(self.dtype_issues),
        }


def check_schema(frame: pd.DataFrame) -> SchemaCheck:
    """Compare ``frame`` against the expected column set and dtype family.

    The check is structural only: it never looks at values, so it can run before (or
    independently of) value validation.

    Args:
        frame: Raw transaction frame loaded from CSV.

    Returns:
        A :class:`SchemaCheck` listing missing, unexpected or wrongly typed columns.
    """
    present = tuple(str(column) for column in frame.columns)
    missing = tuple(column for column in EXPECTED_COLUMNS if column not in present)
    unexpected = tuple(column for column in present if column not in EXPECTED_COLUMNS)

    dtype_issues: list[str] = []
    for column in EXPECTED_COLUMNS:
        if column not in present:
            continue
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series):
            dtype_issues.append(f"{column}: expected a numeric dtype, found {series.dtype}")

    return SchemaCheck(
        missing_columns=missing,
        unexpected_columns=unexpected,
        dtype_issues=tuple(dtype_issues),
    )


def column_dtypes(frame: pd.DataFrame) -> dict[str, str]:
    """Return ``{column: dtype}`` for every column, as strings for JSON output."""
    return {str(column): str(dtype) for column, dtype in frame.dtypes.items()}


def schema_contract() -> dict[str, Any]:
    """Return the documented contract as a JSON-serialisable dictionary.

    Useful for reports and for comparing a persisted manifest with the contract that produced
    it.
    """
    return {
        "version": SCHEMA_VERSION,
        "expected_column_count": EXPECTED_COLUMN_COUNT,
        "columns": list(EXPECTED_COLUMNS),
        "numeric_columns": list(NUMERIC_COLUMNS),
        "time_column": TIME_COLUMN,
        "amount_column": AMOUNT_COLUMN,
        "label_column": LABEL_COLUMN,
        "label_domain": list(EXPECTED_LABELS),
    }
