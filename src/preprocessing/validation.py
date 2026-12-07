"""Pre-split audits and the duplicate policy for Phase 4.

Phase 3 measured 1,081 fully duplicated rows in 773 groups. This module makes the Phase 4 policy
explicit instead of silently dropping them:

* **No row is dropped or deduplicated.** The raw file is the record of what happened; deleting
  rows would change the measured fraud rate and is a modelling decision, not a cleaning step.
* The splitter never places one timestamp in two partitions, so exact duplicates that share a
  timestamp stay together.
* Duplicates that are byte-identical but carry *different* timestamps could still land in
  different partitions. They are counted and reported by
  :func:`duplicate_span_report`, so Phase 5 can quantify the contamination instead of assuming
  it away.

Duplicate grouping uses 64-bit row hashes for speed. A hash collision only affects these counts
(never row selection), and the probability is negligible for ~285k rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN, TIME_COLUMN
from src.preprocessing.preprocessor import PreprocessingError
from src.preprocessing.split import PARTITION_NAMES, SplitResult


@dataclass(frozen=True)
class PreprocessingAudit:
    """Facts recorded before any transformation is fitted.

    Attributes:
        rows: Row count.
        missing_cells: Total missing cells across all columns.
        duplicate_rows: Redundant copies (every row except the first in each duplicate group),
            the same definition used by the Phase 2 manifest and Phase 3 EDA.
        duplicate_rows_involved: All rows belonging to a duplicate group.
        duplicate_groups: Number of distinct duplicated row values.
        zero_amounts: Rows with ``Amount == 0`` (real observations, kept).
        negative_amounts: Rows with ``Amount < 0`` (blocking).
        negative_times: Rows with ``Time < 0`` (blocking).
        fraud_rows: Rows with ``Class == 1``.
        legitimate_rows: Rows with ``Class == 0``.
    """

    rows: int
    missing_cells: int
    duplicate_rows: int
    duplicate_rows_involved: int
    duplicate_groups: int
    zero_amounts: int
    negative_amounts: int
    negative_times: int
    fraud_rows: int
    legitimate_rows: int

    def as_dict(self) -> dict[str, int]:
        """Return a JSON-serialisable representation."""
        return {
            "rows": self.rows,
            "missing_cells": self.missing_cells,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_rows_involved": self.duplicate_rows_involved,
            "duplicate_groups": self.duplicate_groups,
            "zero_amounts": self.zero_amounts,
            "negative_amounts": self.negative_amounts,
            "negative_times": self.negative_times,
            "fraud_rows": self.fraud_rows,
            "legitimate_rows": self.legitimate_rows,
        }


@dataclass(frozen=True)
class DuplicateSpanReport:
    """How exact duplicates are distributed across the split.

    Attributes:
        duplicate_rows: Redundant copies (all but the first row of each duplicate group).
        duplicate_rows_involved: All rows belonging to a duplicate group.
        duplicate_groups: Distinct duplicated row values.
        spanning_groups: Duplicated value groups present in more than one partition.
        spanning_rows: Rows belonging to those groups.
        policy: Short identifier for the documented handling policy.
    """

    duplicate_rows: int
    duplicate_rows_involved: int
    duplicate_groups: int
    spanning_groups: int
    spanning_rows: int
    policy: str

    def as_dict(self) -> dict[str, int | str]:
        """Return a JSON-serialisable representation."""
        return {
            "duplicate_rows": self.duplicate_rows,
            "duplicate_rows_involved": self.duplicate_rows_involved,
            "duplicate_groups": self.duplicate_groups,
            "spanning_groups": self.spanning_groups,
            "spanning_rows": self.spanning_rows,
            "policy": self.policy,
        }


def audit_frame(frame: pd.DataFrame) -> PreprocessingAudit:
    """Audit ``frame`` without modifying it.

    Args:
        frame: Raw transactions containing ``Time``, ``Amount`` and ``Class``.

    Returns:
        A :class:`PreprocessingAudit` with counts only.

    Raises:
        PreprocessingError: If a required column is missing.
    """
    missing = [
        column
        for column in (TIME_COLUMN, AMOUNT_COLUMN, LABEL_COLUMN)
        if column not in frame.columns
    ]
    if missing:
        raise PreprocessingError(f"frame is missing required column(s): {missing}")

    duplicate_mask = frame.duplicated(keep=False)
    amount = frame[AMOUNT_COLUMN]
    times = frame[TIME_COLUMN]
    labels = frame[LABEL_COLUMN]

    return PreprocessingAudit(
        rows=int(len(frame)),
        missing_cells=int(frame.isna().sum().sum()),
        duplicate_rows=int(frame.duplicated(keep="first").sum()),
        duplicate_rows_involved=int(duplicate_mask.sum()),
        duplicate_groups=int(frame.loc[duplicate_mask].drop_duplicates().shape[0]),
        zero_amounts=int((amount == 0).sum()),
        negative_amounts=int((amount < 0).sum()),
        negative_times=int((times < 0).sum()),
        fraud_rows=int((labels == 1).sum()),
        legitimate_rows=int((labels == 0).sum()),
    )


def assert_preprocessing_ready(frame: pd.DataFrame) -> PreprocessingAudit:
    """Audit the frame and reject conditions that would make feature building unsafe.

    Args:
        frame: Raw transactions.

    Returns:
        The audit, when no blocking condition is present.

    Raises:
        PreprocessingError: If values are missing, amounts or times are negative, or the label is
            not binary. Duplicates are **not** blocking: they are reported and preserved.
    """
    audit = audit_frame(frame)
    problems: list[str] = []
    if audit.missing_cells:
        problems.append(f"{audit.missing_cells} missing cell(s); no imputer is fitted")
    if audit.negative_amounts:
        problems.append(
            f"{audit.negative_amounts} negative Amount value(s); log1p needs Amount >= 0"
        )
    if audit.negative_times:
        problems.append(f"{audit.negative_times} negative Time value(s)")
    labels = set(frame[LABEL_COLUMN].unique().tolist())
    invalid_labels = sorted(labels - {0, 1})
    if invalid_labels:
        problems.append(f"Class contains non-binary value(s): {invalid_labels}")
    if problems:
        raise PreprocessingError("frame is not ready for preprocessing: " + "; ".join(problems))
    return audit


def duplicate_span_report(result: SplitResult) -> DuplicateSpanReport:
    """Count exact duplicates overall and those that cross a partition boundary.

    Args:
        result: Output of :func:`src.preprocessing.split.chronological_split`.

    Returns:
        A :class:`DuplicateSpanReport`. A non-zero ``spanning_rows`` is a warning to quantify in
        the modelling phase; it is never resolved by deleting rows here.
    """
    frames = result.frames
    hashes = {
        name: pd.util.hash_pandas_object(frames[name], index=False).to_numpy(dtype=np.uint64)
        for name in PARTITION_NAMES
    }
    combined = np.concatenate([hashes[name] for name in PARTITION_NAMES])
    if combined.size == 0:
        return DuplicateSpanReport(0, 0, 0, 0, 0, "duplicates_preserved_reported")

    values, counts = np.unique(combined, return_counts=True)
    duplicated = values[counts > 1]
    duplicate_counts = counts[counts > 1]
    membership: dict[int, int] = {}
    for position, name in enumerate(PARTITION_NAMES):
        for value in np.unique(hashes[name]).tolist():
            membership[value] = membership.get(value, 0) | (1 << position)

    spanning = np.array(
        sorted(value for value, mask in membership.items() if bin(mask).count("1") > 1),
        dtype=np.uint64,
    )
    spanning_rows = (
        int(sum(int(np.isin(hashes[name], spanning).sum()) for name in PARTITION_NAMES))
        if spanning.size
        else 0
    )
    return DuplicateSpanReport(
        duplicate_rows=int((duplicate_counts - 1).sum()),
        duplicate_rows_involved=int(duplicate_counts.sum()),
        duplicate_groups=int(duplicated.size),
        spanning_groups=int(spanning.size),
        spanning_rows=spanning_rows,
        policy="duplicates_preserved_reported",
    )


def audit_as_dict(audit: PreprocessingAudit) -> dict[str, Any]:
    """Return the audit as a plain dictionary (JSON-ready)."""
    return audit.as_dict()
