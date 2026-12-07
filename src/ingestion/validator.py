"""Value-level validation of raw transactions.

The validator reports; it never repairs. Duplicate rows, suspicious amounts and malformed
values are surfaced as structured issues so that a human (or a later, explicitly configured
cleaning step) decides what to do. The raw file is preserved exactly as downloaded.

Every issue carries a stable ``code`` so downstream tooling and reports can rely on it, and a
``severity``: ``error`` means the dataset must not be used for modelling as-is, ``warning`` means
the finding is real but does not block use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from src.ingestion.schema import (
    AMOUNT_COLUMN,
    EXPECTED_LABELS,
    LABEL_COLUMN,
    NUMERIC_COLUMNS,
    TIME_COLUMN,
    check_schema,
)

logger = logging.getLogger(__name__)

ERROR: Final[str] = "error"
WARNING: Final[str] = "warning"


@dataclass(frozen=True)
class QualityIssue:
    """A single finding produced by validation.

    Attributes:
        code: Stable machine-readable identifier (for example ``duplicate_rows``).
        severity: Either ``"error"`` or ``"warning"``.
        message: Human-readable explanation with the observed count.
        count: Number of affected rows or columns (0 when not countable).
        columns: Columns the finding applies to, when relevant.
    """

    code: str
    severity: str
    message: str
    count: int = 0
    columns: tuple[str, ...] = ()

    @property
    def is_error(self) -> bool:
        """Whether this finding blocks use of the dataset."""
        return self.severity == ERROR

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
            "columns": list(self.columns),
        }


@dataclass(frozen=True)
class ValidationConfig:
    """Policy switches for dataset validation.

    Attributes:
        require_no_missing_values: Treat missing values as an error (default) rather than a
            warning.
        fail_on_duplicates: Treat duplicate rows as an error. Default is a warning because the
            public dataset is known to contain a small number of duplicates and dropping them
            silently would change the data.
        fail_on_negative_amounts: Treat negative ``Amount`` values as an error (default).
        fail_on_unsorted_time: Treat a non-monotonic ``Time`` column as an error. Default is a
            warning: sorting belongs to the splitting stage, which records what it did.
    """

    require_no_missing_values: bool = True
    fail_on_duplicates: bool = False
    fail_on_negative_amounts: bool = True
    fail_on_unsorted_time: bool = False


DEFAULT_CONFIG: Final[ValidationConfig] = ValidationConfig()


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating one transaction frame.

    Attributes:
        issues: Every finding, in a deterministic order.
    """

    issues: tuple[QualityIssue, ...] = ()

    @property
    def errors(self) -> tuple[QualityIssue, ...]:
        """Blocking findings."""
        return tuple(issue for issue in self.issues if issue.is_error)

    @property
    def warnings(self) -> tuple[QualityIssue, ...]:
        """Non-blocking findings."""
        return tuple(issue for issue in self.issues if not issue.is_error)

    @property
    def is_valid(self) -> bool:
        """Whether the dataset passed validation (no blocking findings)."""
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the whole result."""
        return {
            "is_valid": self.is_valid,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [issue.as_dict() for issue in self.errors],
            "warnings": [issue.as_dict() for issue in self.warnings],
            "issues": [issue.as_dict() for issue in self.issues],
        }


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Coerce one column to numeric, turning unparsable text into ``NaN``."""
    return pd.to_numeric(frame[column], errors="coerce")


def _severity(condition: bool, *, error: str = ERROR) -> str:
    """Return ``error`` when ``condition`` holds, otherwise ``warning``."""
    return error if condition else WARNING


def validate_transactions(
    frame: pd.DataFrame,
    config: ValidationConfig | None = None,
) -> ValidationResult:
    """Validate a raw transaction frame against the schema and value rules.

    Checks performed, in order:

    1. the frame is not empty;
    2. the schema matches (31 columns, numeric dtypes, no unknown columns);
    3. no missing values;
    4. no duplicate rows (reported, never removed);
    5. every numeric column parses as a number (no text values);
    6. no infinite values;
    7. ``Class`` is binary with values in ``{0, 1}``;
    8. ``Amount`` is not negative;
    9. ``Time`` is monotonically non-decreasing (warning by default).

    Args:
        frame: Raw frame as returned by
            :func:`src.ingestion.loader.load_raw_transactions`.
        config: Policy switches; defaults to :data:`DEFAULT_CONFIG`.

    Returns:
        A :class:`ValidationResult`; callers should branch on ``is_valid``.
    """
    settings = config or DEFAULT_CONFIG
    issues: list[QualityIssue] = []

    if frame.shape[0] == 0 or frame.shape[1] == 0:
        issues.append(
            QualityIssue(
                code="empty_dataset",
                severity=ERROR,
                message="The dataset has no rows or no columns; nothing can be validated.",
            )
        )
        return ValidationResult(tuple(issues))

    schema = check_schema(frame)
    if schema.missing_columns:
        issues.append(
            QualityIssue(
                code="schema_missing_columns",
                severity=ERROR,
                message=(
                    f"{len(schema.missing_columns)} expected column(s) are missing: "
                    f"{', '.join(schema.missing_columns)}. The file is not the ULB dataset or "
                    "the header was altered."
                ),
                count=len(schema.missing_columns),
                columns=schema.missing_columns,
            )
        )
    if schema.unexpected_columns:
        issues.append(
            QualityIssue(
                code="schema_unexpected_columns",
                severity=WARNING,
                message=(
                    f"{len(schema.unexpected_columns)} unexpected column(s) found: "
                    f"{', '.join(schema.unexpected_columns)}. They are ignored by the contract; "
                    "confirm the dataset version."
                ),
                count=len(schema.unexpected_columns),
                columns=schema.unexpected_columns,
            )
        )
    for detail in schema.dtype_issues:
        column = detail.split(":", 1)[0]
        issues.append(
            QualityIssue(
                code="schema_dtype",
                severity=ERROR,
                message=f"Unexpected dtype — {detail}.",
                count=1,
                columns=(column,),
            )
        )

    missing_per_column = {str(column): int(count) for column, count in frame.isna().sum().items()}
    missing_total = sum(missing_per_column.values())
    if missing_total:
        affected = tuple(column for column, count in missing_per_column.items() if count)
        issues.append(
            QualityIssue(
                code="missing_values",
                severity=_severity(settings.require_no_missing_values),
                message=(
                    f"{missing_total} missing value(s) across {len(affected)} column(s); the "
                    "dataset is expected to be complete."
                ),
                count=missing_total,
                columns=affected,
            )
        )

    duplicate_count = int(frame.duplicated().sum())
    if duplicate_count:
        issues.append(
            QualityIssue(
                code="duplicate_rows",
                severity=_severity(settings.fail_on_duplicates),
                message=(
                    f"{duplicate_count} fully duplicated row(s) detected. They are reported and "
                    "preserved; raw data is never modified."
                ),
                count=duplicate_count,
            )
        )

    non_numeric_columns: list[str] = []
    non_numeric_total = 0
    infinite_columns: list[str] = []
    infinite_total = 0

    for column in NUMERIC_COLUMNS:
        if column not in frame.columns:
            continue
        raw = frame[column]
        numeric = _numeric_series(frame, column)
        unparsable = int(numeric.isna().sum() - raw.isna().sum())
        if unparsable:
            non_numeric_columns.append(column)
            non_numeric_total += unparsable
        floating = numeric.astype("float64")
        infinite = int(np.isinf(floating).sum())
        if infinite:
            infinite_columns.append(column)
            infinite_total += infinite

    if non_numeric_total:
        issues.append(
            QualityIssue(
                code="non_numeric_values",
                severity=ERROR,
                message=(
                    f"{non_numeric_total} non-numeric value(s) found in "
                    f"{len(non_numeric_columns)} numeric column(s); the dataset is corrupted or "
                    "mis-delimited."
                ),
                count=non_numeric_total,
                columns=tuple(non_numeric_columns),
            )
        )

    if infinite_total:
        issues.append(
            QualityIssue(
                code="infinite_values",
                severity=ERROR,
                message=(
                    f"{infinite_total} infinite value(s) found in "
                    f"{len(infinite_columns)} column(s); these cannot be used for modelling."
                ),
                count=infinite_total,
                columns=tuple(infinite_columns),
            )
        )

    if LABEL_COLUMN in frame.columns:
        labels = _numeric_series(frame, LABEL_COLUMN)
        invalid_labels = labels.notna() & ~labels.isin(EXPECTED_LABELS)
        invalid_count = int(invalid_labels.sum())
        if invalid_count:
            observed = sorted({str(value) for value in labels[invalid_labels].unique()})
            issues.append(
                QualityIssue(
                    code="invalid_label_values",
                    severity=ERROR,
                    message=(
                        f"{invalid_count} row(s) have a label outside {{0, 1}}; observed "
                        f"values: {', '.join(observed)}. The label column is not a binary fraud "
                        "indicator."
                    ),
                    count=invalid_count,
                    columns=(LABEL_COLUMN,),
                )
            )

    if AMOUNT_COLUMN in frame.columns:
        amounts = _numeric_series(frame, AMOUNT_COLUMN)
        negative_count = int((amounts < 0).sum())
        if negative_count:
            issues.append(
                QualityIssue(
                    code="negative_amounts",
                    severity=_severity(settings.fail_on_negative_amounts),
                    message=(
                        f"{negative_count} transaction(s) have a negative Amount. Negative "
                        "amounts are preserved and reported; decide explicitly (refund vs. "
                        "corruption) before modelling."
                    ),
                    count=negative_count,
                    columns=(AMOUNT_COLUMN,),
                )
            )

    if TIME_COLUMN in frame.columns:
        times = _numeric_series(frame, TIME_COLUMN)
        backward_steps = int((times.diff() < 0).sum())
        if backward_steps:
            issues.append(
                QualityIssue(
                    code="unsorted_time",
                    severity=_severity(settings.fail_on_unsorted_time),
                    message=(
                        f"Time decreases on {backward_steps} row(s). Chronological processing "
                        "must sort explicitly and record the sort."
                    ),
                    count=backward_steps,
                    columns=(TIME_COLUMN,),
                )
            )

    result = ValidationResult(tuple(issues))
    logger.info(
        "Validated raw transactions: rows=%d, errors=%d, warnings=%d",
        frame.shape[0],
        len(result.errors),
        len(result.warnings),
    )
    return result
