"""Synthetic transaction fixtures for ingestion tests.

The frames produced here are **test data**, not the real dataset. They follow the documented
31-column contract so schema, validation, manifest and report logic can be exercised without
downloading anything from Kaggle.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN, PCA_COLUMNS, TIME_COLUMN

TransactionFactory = Callable[..., pd.DataFrame]


def build_transactions(
    rows: int = 10,
    *,
    fraud_rows: int = 2,
    start_time: int = 0,
    step_seconds: int = 60,
    base_amount: float = 10.0,
) -> pd.DataFrame:
    """Build a deterministic synthetic frame matching the 31-column contract."""
    data: dict[str, list[float] | list[int]] = {
        TIME_COLUMN: [start_time + row * step_seconds for row in range(rows)],
    }
    for offset, column in enumerate(PCA_COLUMNS, start=1):
        data[column] = [float(offset) + 0.001 * row for row in range(rows)]
    data[AMOUNT_COLUMN] = [base_amount + float(row) for row in range(rows)]
    data[LABEL_COLUMN] = [1 if row >= rows - fraud_rows else 0 for row in range(rows)]
    return pd.DataFrame(data)


@pytest.fixture
def make_transactions() -> TransactionFactory:
    """Return a factory for synthetic transaction frames."""
    return build_transactions


@pytest.fixture
def transactions() -> pd.DataFrame:
    """A small, valid synthetic frame: 10 rows, 2 frauds."""
    return build_transactions()


def write_transactions_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write ``frame`` to ``path`` as CSV without an index, returning the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
