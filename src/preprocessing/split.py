"""Chronological, leakage-safe train/validation/test splitting.

Transactions are ordered by the elapsed-seconds ``Time`` column and cut into three consecutive
windows. Nothing is shuffled: shuffling would place two ends of the same fraud burst — or two
copies of a duplicated row — on both sides of a boundary.

**Boundary rule.** A split boundary must fall *between* timestamps. If the row count implied by a
fraction lands in the middle of a timestamp group, the boundary is moved forward to the start of
the next group, so no single timestamp can appear in two partitions. The cost is that partitions
can be a few rows larger or smaller than the exact fraction, and that cost is reported instead of
being hidden.

Row order inside a partition follows the original file order (a stable sort), and the original
DataFrame index is preserved so any output row can be traced back to the CSV row it came from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
import yaml

from src.ingestion.schema import LABEL_COLUMN, TIME_COLUMN

DEFAULT_SPLIT_CONFIG: Final[Path] = Path("configs/split.yaml")
FRACTION_TOLERANCE: Final[float] = 1e-9

PartitionName = Literal["train", "validation", "test"]
PARTITION_NAMES: Final[tuple[PartitionName, ...]] = ("train", "validation", "test")


class SplitError(ValueError):
    """Raised when a chronological split cannot be produced safely."""


@dataclass(frozen=True)
class SplitFractions:
    """Requested share of rows for each partition.

    Attributes:
        train: Share for the earliest window.
        validation: Share for the middle window.
        test: Share for the latest window.
    """

    train: float = 0.6
    validation: float = 0.2
    test: float = 0.2

    def validate(self) -> None:
        """Check that each fraction is a usable probability and that they sum to one.

        Raises:
            SplitError: If a fraction is not in ``(0, 1)`` or the total differs from 1.
        """
        values = {"train": self.train, "validation": self.validation, "test": self.test}
        for name, value in values.items():
            if not math.isfinite(value) or not 0.0 < value < 1.0:
                raise SplitError(f"split fraction '{name}' must be in (0, 1), found {value!r}")
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > FRACTION_TOLERANCE:
            raise SplitError(
                f"split fractions must sum to 1.0, found {total!r} "
                f"(train={self.train}, validation={self.validation}, test={self.test})"
            )

    def as_dict(self) -> dict[str, float]:
        """Return a JSON-serialisable representation."""
        return {"train": self.train, "validation": self.validation, "test": self.test}


@dataclass(frozen=True)
class SplitConfig:
    """Column names and fractions used to split a frame.

    Attributes:
        fractions: Requested partition shares.
        time_column: Ordering column.
        label_column: Label column summarised per partition.
    """

    fractions: SplitFractions = field(default_factory=SplitFractions)
    time_column: str = TIME_COLUMN
    label_column: str = LABEL_COLUMN

    def validate(self) -> None:
        """Validate the fractions and the column contract.

        Raises:
            SplitError: If fractions are invalid or the label equals the ordering column.
        """
        self.fractions.validate()
        if not self.time_column:
            raise SplitError("time_column must be a non-empty column name")
        if not self.label_column:
            raise SplitError("label_column must be a non-empty column name")
        if self.time_column == self.label_column:
            raise SplitError("time_column and label_column must be different columns")


@dataclass(frozen=True)
class PartitionSummary:
    """Facts about one partition, as printed and written to JSON.

    Attributes:
        name: ``train``, ``validation`` or ``test``.
        rows: Row count.
        fraud_rows: Rows with ``Class == 1``.
        fraud_rate: ``fraud_rows / rows`` as a fraction.
        time_min: Earliest elapsed seconds in the partition.
        time_max: Latest elapsed seconds in the partition.
        row_id_min: Smallest original index label in the partition.
        row_id_max: Largest original index label in the partition.
    """

    name: str
    rows: int
    fraud_rows: int
    fraud_rate: float
    time_min: float
    time_max: float
    row_id_min: int
    row_id_max: int

    @property
    def seconds_span(self) -> float:
        """Length of the partition in elapsed seconds."""
        return self.time_max - self.time_min

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "partition": self.name,
            "rows": self.rows,
            "fraud_rows": self.fraud_rows,
            "fraud_percentage": self.fraud_rate * 100.0,
            "time_min_seconds": self.time_min,
            "time_max_seconds": self.time_max,
            "time_span_hours": self.seconds_span / 3_600.0,
            "row_id_min": self.row_id_min,
            "row_id_max": self.row_id_max,
        }


@dataclass(frozen=True)
class SplitResult:
    """Three consecutive partitions plus the fractions that produced them.

    Attributes:
        train: Earliest window.
        validation: Middle window.
        test: Latest window.
        fractions: Fractions requested by the caller (actual sizes may differ slightly because
            boundaries snap to timestamp groups).
        source_rows: Row count of the frame that was split.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fractions: SplitFractions
    source_rows: int

    @property
    def frames(self) -> dict[PartitionName, pd.DataFrame]:
        """Partitions keyed by name, in chronological order."""
        return {"train": self.train, "validation": self.validation, "test": self.test}

    def summaries(self) -> tuple[PartitionSummary, ...]:
        """Compute per-partition counts, fraud rates and timestamp ranges."""
        return tuple(_summarise(name, self.frames[name]) for name in PARTITION_NAMES)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the split."""
        return {
            "fractions_requested": self.fractions.as_dict(),
            "source_rows": self.source_rows,
            "partitions": [summary.as_dict() for summary in self.summaries()],
        }


def chronological_split(
    frame: pd.DataFrame,
    fractions: SplitFractions | None = None,
    *,
    time_column: str = TIME_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> SplitResult:
    """Split ``frame`` into consecutive train/validation/test windows ordered by ``Time``.

    Args:
        frame: Raw transactions in any row order. Not modified.
        fractions: Requested partition shares; defaults to 60/20/20.
        time_column: Ordering column.
        label_column: Label column used only for the per-partition summary.

    Returns:
        A :class:`SplitResult` whose frames keep the original index labels.

    Raises:
        SplitError: If the frame is empty, lacks the required columns, contains missing or
            non-finite times, has duplicate index labels, or cannot be cut into three non-empty
            timestamp-disjoint windows.
    """
    requested = fractions or SplitFractions()
    requested.validate()
    _validate_frame(frame, time_column=time_column, label_column=label_column)

    if not frame.index.is_unique:
        raise SplitError(
            "frame index labels are not unique; row identifiers must stay unique for "
            "traceability. Reset the index or load the file again."
        )

    ordered = frame.sort_values(time_column, kind="mergesort")
    times = ordered[time_column].to_numpy(dtype=float)
    total = times.size

    train_target = int(total * requested.train)
    validation_target = int(total * requested.validation)
    if train_target < 1 or validation_target < 1:
        raise SplitError(
            f"frame has {total} rows, too few for fractions {requested.as_dict()} "
            "to produce three non-empty partitions"
        )

    train_end, validation_end = _boundaries(times, (train_target, train_target + validation_target))
    if train_end <= 0 or validation_end <= train_end or validation_end >= total:
        raise SplitError(
            "cannot place both boundaries between timestamp groups: "
            f"train_end={train_end}, validation_end={validation_end}, rows={total}. "
            "Use different fractions, or a frame with more distinct timestamps."
        )

    result = SplitResult(
        train=ordered.iloc[:train_end].copy(),
        validation=ordered.iloc[train_end:validation_end].copy(),
        test=ordered.iloc[validation_end:].copy(),
        fractions=requested,
        source_rows=total,
    )
    assert_chronological_order(result, time_column=time_column)
    return result


def assert_chronological_order(
    result: SplitResult,
    *,
    time_column: str = TIME_COLUMN,
) -> None:
    """Assert that partitions are strictly ordered and timestamp-disjoint.

    The comparison is strict on purpose: an equal timestamp on both sides of a boundary would
    mean a timestamp group was split, which the boundary rule forbids.

    Args:
        result: Split under test.
        time_column: Ordering column.

    Raises:
        SplitError: If a boundary is not strictly increasing, a partition is empty, rows were
            lost or duplicated, or the concatenation no longer matches the source row count.
    """
    train, validation, test = result.train, result.validation, result.test
    for name, partition in result.frames.items():
        if partition.empty:
            raise SplitError(f"partition '{name}' is empty")
        if time_column not in partition.columns:
            raise SplitError(f"partition '{name}' is missing the ordering column {time_column!r}")
        values = partition[time_column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise SplitError(f"partition '{name}' contains non-finite {time_column} values")

    train_max = float(train[time_column].max())
    validation_min = float(validation[time_column].min())
    validation_max = float(validation[time_column].max())
    test_min = float(test[time_column].min())

    if not train_max < validation_min:
        raise SplitError(
            f"train/validation boundary is not chronological: "
            f"max(train)={train_max}, min(validation)={validation_min}"
        )
    if not validation_max < test_min:
        raise SplitError(
            f"validation/test boundary is not chronological: "
            f"max(validation)={validation_max}, min(test)={test_min}"
        )

    combined = pd.concat([train, validation, test])
    if len(combined) != result.source_rows:
        raise SplitError(
            f"split changed the row count: {len(combined)} rows produced from "
            f"{result.source_rows} source rows"
        )
    if not combined.index.is_unique:
        raise SplitError("rows appear in more than one partition (duplicate index labels)")
    if set(combined.index) != set(train.index) | set(validation.index) | set(test.index):
        raise SplitError("partition indices do not reconstruct the source frame")


def load_split_config(path: Path | str = DEFAULT_SPLIT_CONFIG) -> SplitConfig:
    """Read and validate split settings from a YAML file.

    Args:
        path: YAML file location.

    Returns:
        The validated split configuration.

    Raises:
        SplitError: If the file is missing, is not valid YAML, or contains unknown keys or
            invalid fractions.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise SplitError(
            f"split configuration not found: {resolved.resolve()}. "
            "Use configs/split.yaml or pass --split-config."
        )
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SplitError(f"invalid YAML in {resolved.resolve()}: {exc}") from exc

    if not isinstance(payload, dict):
        raise SplitError(f"split configuration must be a mapping: {resolved.resolve()}")
    unknown = set(payload) - {"fractions", "time_column", "label_column"}
    if unknown:
        raise SplitError(
            f"unknown split-configuration key(s): {sorted(unknown)}. "
            "Allowed keys: ['fractions', 'label_column', 'time_column']"
        )

    fractions_payload = payload.get("fractions")
    if not isinstance(fractions_payload, dict):
        raise SplitError("split configuration must define a 'fractions' mapping")
    unknown_fractions = set(fractions_payload) - set(PARTITION_NAMES)
    if unknown_fractions:
        raise SplitError(
            f"unknown partition name(s) in fractions: {sorted(unknown_fractions)}. "
            f"Allowed: {list(PARTITION_NAMES)}"
        )
    missing_fractions = set(PARTITION_NAMES) - set(fractions_payload)
    if missing_fractions:
        raise SplitError(f"missing fraction(s): {sorted(missing_fractions)}")

    fractions = SplitFractions(
        train=_fraction(fractions_payload, "train"),
        validation=_fraction(fractions_payload, "validation"),
        test=_fraction(fractions_payload, "test"),
    )
    config = SplitConfig(
        fractions=fractions,
        time_column=str(payload.get("time_column", TIME_COLUMN)),
        label_column=str(payload.get("label_column", LABEL_COLUMN)),
    )
    config.validate()
    return config


def _fraction(mapping: dict[str, Any], key: str) -> float:
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SplitError(f"split fraction '{key}' must be a number, found {value!r}")
    return float(value)


def _boundaries(times: np.ndarray, targets: tuple[int, int]) -> tuple[int, int]:
    """Return boundary indices snapped forward to the next timestamp change."""
    if times.size < 2:
        raise SplitError(f"frame has {times.size} row(s); at least 2 are required to split")
    changes = np.flatnonzero(times[1:] != times[:-1]) + 1
    boundaries: list[int] = []
    previous = 0
    for target in targets:
        candidates = changes[(changes >= target) & (changes > previous)]
        boundary = int(candidates[0]) if candidates.size else int(times.size)
        boundaries.append(boundary)
        previous = boundary
    return boundaries[0], boundaries[1]


def _validate_frame(frame: pd.DataFrame, *, time_column: str, label_column: str) -> None:
    if frame.empty:
        raise SplitError("cannot split an empty frame")
    missing = [column for column in (time_column, label_column) if column not in frame.columns]
    if missing:
        raise SplitError(f"frame is missing required column(s): {missing}")
    times = frame[time_column]
    if not pd.api.types.is_numeric_dtype(times):
        raise SplitError(f"{time_column} must be numeric, found dtype {times.dtype}")
    if times.isna().any():
        raise SplitError(f"{time_column} contains {int(times.isna().sum())} missing value(s)")
    if not np.all(np.isfinite(times.to_numpy(dtype=float))):
        raise SplitError(f"{time_column} contains non-finite values")
    if frame[label_column].isna().any():
        raise SplitError(f"{label_column} contains missing values")


def _summarise(name: PartitionName, partition: pd.DataFrame) -> PartitionSummary:
    labels = partition[LABEL_COLUMN]
    rows = int(len(partition))
    fraud_rows = int((labels == 1).sum())
    times = partition[TIME_COLUMN]
    index_values = partition.index.to_numpy()
    return PartitionSummary(
        name=name,
        rows=rows,
        fraud_rows=fraud_rows,
        fraud_rate=fraud_rows / rows if rows else 0.0,
        time_min=float(times.min()),
        time_max=float(times.max()),
        row_id_min=int(index_values.min()),
        row_id_max=int(index_values.max()),
    )
