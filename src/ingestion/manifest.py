"""Dataset manifest: a reproducible fingerprint of the raw file and its contents.

A manifest answers "which exact data produced this result?". It records the file's SHA-256 and
size, the shape, per-column dtypes, missing-value counts, duplicate count, class balance and
the ``Time`` range, together with a UTC generation timestamp. Training runs and model cards can
quote it, so a reported metric is always tied to a specific file.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingestion.loader import fingerprint_file
from src.ingestion.schema import (
    DATASET_NAME,
    DATASET_URL,
    LABEL_COLUMN,
    PCA_COLUMNS,
    SCHEMA_VERSION,
    TIME_COLUMN,
    column_dtypes,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable description of one raw dataset file and its contents.

    All counts and statistics are computed from the loaded frame; nothing here is estimated or
    copied from documentation.

    Attributes:
        dataset_name: Human-readable dataset name.
        dataset_source: Canonical dataset URL.
        file_name: File name as found on disk.
        file_size_bytes: File size in bytes.
        sha256: SHA-256 hex digest of the file.
        rows: Number of transaction rows.
        columns: Number of columns.
        column_names: Column names in file order.
        column_dtypes: Mapping of column name to pandas dtype string.
        missing_value_counts: Mapping of column name to missing-value count.
        missing_value_total: Total missing cells.
        duplicate_rows: Count of fully duplicated rows (not removed).
        legitimate_count: Rows with ``Class == 0``.
        fraud_count: Rows with ``Class == 1``.
        fraud_percentage: ``fraud_count / rows * 100`` (0.0 for an empty frame).
        time_min_seconds: Smallest ``Time`` value, or ``None`` when unavailable.
        time_max_seconds: Largest ``Time`` value, or ``None`` when unavailable.
        time_span_seconds: ``time_max_seconds - time_min_seconds``, or ``None``.
        generated_at_utc: ISO-8601 UTC timestamp of manifest creation.
        schema_version: Version of the ingestion schema contract.
    """

    dataset_name: str
    dataset_source: str
    file_name: str
    file_size_bytes: int
    sha256: str
    rows: int
    columns: int
    column_names: tuple[str, ...]
    column_dtypes: dict[str, str]
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    missing_value_total: int = 0
    duplicate_rows: int = 0
    legitimate_count: int = 0
    fraud_count: int = 0
    fraud_percentage: float = 0.0
    time_min_seconds: float | None = None
    time_max_seconds: float | None = None
    time_span_seconds: float | None = None
    generated_at_utc: str = ""
    schema_version: str = SCHEMA_VERSION

    @property
    def time_span_hours(self) -> float | None:
        """Time span of the dataset in hours, or ``None`` when ``Time`` is unavailable."""
        if self.time_span_seconds is None:
            return None
        return self.time_span_seconds / 3600.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation, grouped by concern."""
        return {
            "schema_version": self.schema_version,
            "generated_at_utc": self.generated_at_utc,
            "dataset": {
                "name": self.dataset_name,
                "source": self.dataset_source,
                "file_name": self.file_name,
                "file_size_bytes": self.file_size_bytes,
                "sha256": self.sha256,
            },
            "shape": {"rows": self.rows, "columns": self.columns},
            "columns": {
                "names": list(self.column_names),
                "dtypes": dict(self.column_dtypes),
                "pca_columns": list(PCA_COLUMNS),
            },
            "missing_values": {
                "total": self.missing_value_total,
                "by_column": dict(self.missing_value_counts),
            },
            "duplicates": {"duplicate_rows": self.duplicate_rows},
            "labels": {
                "column": LABEL_COLUMN,
                "fraud": self.fraud_count,
                "legitimate": self.legitimate_count,
                "fraud_percentage": self.fraud_percentage,
            },
            "time_range": {
                "column": TIME_COLUMN,
                "min_seconds": self.time_min_seconds,
                "max_seconds": self.time_max_seconds,
                "span_seconds": self.time_span_seconds,
                "span_hours": self.time_span_hours,
            },
        }


def _finite_range(series: pd.Series) -> tuple[float | None, float | None]:
    """Return the finite minimum and maximum of a numeric series, ignoring NaN and ±inf."""
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    finite = numeric.replace([float("inf"), float("-inf")], float("nan")).dropna()
    if finite.empty:
        return None, None
    return float(finite.min()), float(finite.max())


def build_manifest(
    frame: pd.DataFrame,
    file_path: Path,
    *,
    generated_at: datetime | None = None,
) -> DatasetManifest:
    """Build a manifest for ``frame`` and the file it was loaded from.

    Args:
        frame: Raw transactions loaded from ``file_path`` (unmodified).
        file_path: Path of the CSV on disk; hashed and measured here.
        generated_at: Timestamp override for tests; defaults to the current UTC time.

    Returns:
        A populated :class:`DatasetManifest`.

    Raises:
        DatasetNotFoundError: If ``file_path`` does not exist.
        OSError: If the file cannot be read for hashing.
    """
    resolved = Path(file_path)
    fingerprint = fingerprint_file(resolved)
    timestamp = generated_at or datetime.now(UTC)

    rows = int(frame.shape[0])
    columns = int(frame.shape[1])

    missing_counts = {str(column): int(count) for column, count in frame.isna().sum().items()}
    duplicate_rows = int(frame.duplicated().sum())

    fraud_count = 0
    legitimate_count = 0
    if LABEL_COLUMN in frame.columns:
        labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
        fraud_count = int((labels == 1).sum())
        legitimate_count = int((labels == 0).sum())

    fraud_percentage = (fraud_count / rows * 100.0) if rows else 0.0

    time_min: float | None = None
    time_max: float | None = None
    time_span: float | None = None
    if TIME_COLUMN in frame.columns:
        time_min, time_max = _finite_range(frame[TIME_COLUMN])
        if time_min is not None and time_max is not None:
            time_span = time_max - time_min

    manifest = DatasetManifest(
        dataset_name=DATASET_NAME,
        dataset_source=DATASET_URL,
        file_name=resolved.name,
        file_size_bytes=fingerprint.size_bytes,
        sha256=fingerprint.sha256,
        rows=rows,
        columns=columns,
        column_names=tuple(str(column) for column in frame.columns),
        column_dtypes=column_dtypes(frame),
        missing_value_counts=missing_counts,
        missing_value_total=sum(missing_counts.values()),
        duplicate_rows=duplicate_rows,
        legitimate_count=legitimate_count,
        fraud_count=fraud_count,
        fraud_percentage=fraud_percentage,
        time_min_seconds=time_min,
        time_max_seconds=time_max,
        time_span_seconds=time_span,
        generated_at_utc=timestamp.astimezone(UTC).isoformat(),
        schema_version=SCHEMA_VERSION,
    )
    logger.info(
        "Built manifest for %s (rows=%d, fraud=%d, sha256=%s)",
        resolved.name,
        rows,
        fraud_count,
        fingerprint.sha256[:12],
    )
    return manifest


def write_manifest(manifest: DatasetManifest, path: Path) -> Path:
    """Write a manifest to ``path`` as indented JSON, creating parent directories.

    Args:
        manifest: Manifest to persist.
        path: Destination JSON path (for example ``data/processed/manifest.json``).

    Returns:
        The path that was written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.as_dict(), indent=2, allow_nan=False)
    destination.write_text(payload + "\n", encoding="utf-8")
    logger.info("Wrote dataset manifest to %s", destination.resolve())
    return destination
