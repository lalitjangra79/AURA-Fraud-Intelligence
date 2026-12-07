"""Tests for the chronological splitter and its configuration contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN, PCA_COLUMNS, TIME_COLUMN
from src.preprocessing.split import (
    SplitError,
    SplitFractions,
    assert_chronological_order,
    chronological_split,
    load_split_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "split.yaml"


def _repeated_time_frame(groups: int = 6, per_group: int = 3) -> pd.DataFrame:
    """Build a frame where several rows share each timestamp."""
    rows = groups * per_group
    data: dict[str, list[float] | list[int]] = {
        TIME_COLUMN: [float(group * 60) for group in range(groups) for _ in range(per_group)],
    }
    for offset, column in enumerate(PCA_COLUMNS, start=1):
        data[column] = [float(offset) + 0.001 * row for row in range(rows)]
    data[AMOUNT_COLUMN] = [10.0 + row for row in range(rows)]
    data[LABEL_COLUMN] = [1 if row % 7 == 0 else 0 for row in range(rows)]
    return pd.DataFrame(data)


@pytest.mark.unit
def test_split_is_chronological_complete_and_traceable(make_transactions) -> None:
    frame = make_transactions(rows=100, fraud_rows=7)
    result = chronological_split(frame, SplitFractions(0.6, 0.2, 0.2))

    train, validation, test = result.train, result.validation, result.test
    assert len(train) + len(validation) + len(test) == len(frame)
    assert train[TIME_COLUMN].max() < validation[TIME_COLUMN].min()
    assert validation[TIME_COLUMN].max() < test[TIME_COLUMN].min()

    # Original index labels are preserved and every source row appears exactly once.
    combined_index = pd.concat([train, validation, test]).index
    assert combined_index.is_unique
    assert set(combined_index) == set(frame.index)
    assert train.index.equals(frame.index[: len(train)])

    assert result.source_rows == len(frame)
    assert_chronological_order(result)


@pytest.mark.unit
def test_split_summaries_are_measured_from_the_partitions(make_transactions) -> None:
    frame = make_transactions(rows=200, fraud_rows=11)
    result = chronological_split(frame, SplitFractions(0.5, 0.25, 0.25))

    for summary in result.summaries():
        partition = result.frames[summary.name]  # type: ignore[index]
        assert summary.rows == len(partition)
        assert summary.fraud_rows == int((partition[LABEL_COLUMN] == 1).sum())
        assert summary.time_min == float(partition[TIME_COLUMN].min())
        assert summary.time_max == float(partition[TIME_COLUMN].max())
        assert summary.row_id_min == int(partition.index.min())
        assert summary.row_id_max == int(partition.index.max())
        assert summary.fraud_rate == pytest.approx(summary.fraud_rows / summary.rows)
    assert sum(summary.fraud_rows for summary in result.summaries()) == 11


@pytest.mark.unit
def test_equal_timestamps_never_cross_a_partition_boundary() -> None:
    frame = _repeated_time_frame(groups=6, per_group=3)
    result = chronological_split(frame, SplitFractions(0.5, 0.25, 0.25))

    partition_times = {
        name: set(partition[TIME_COLUMN].tolist()) for name, partition in result.frames.items()
    }
    assert partition_times["train"].isdisjoint(partition_times["validation"])
    assert partition_times["validation"].isdisjoint(partition_times["test"])
    assert partition_times["train"].isdisjoint(partition_times["test"])

    # Whole timestamp groups stay together: each partition is a multiple of the group size.
    for partition in result.frames.values():
        assert len(partition) % 3 == 0


@pytest.mark.unit
def test_boundaries_snap_forward_so_row_counts_can_differ_from_the_fraction() -> None:
    frame = _repeated_time_frame(groups=10, per_group=4)
    result = chronological_split(frame, SplitFractions(0.55, 0.20, 0.25))
    exact_train = int(len(frame) * 0.55)
    assert len(result.train) >= exact_train
    assert len(result.train) % 4 == 0
    assert len(result.train) != exact_train  # 22 is not a multiple of 4


@pytest.mark.unit
def test_split_is_deterministic_regardless_of_input_row_order() -> None:
    frame = _repeated_time_frame(groups=8, per_group=2)
    shuffled = frame.sample(frac=1.0, random_state=7)

    first = chronological_split(frame, SplitFractions(0.5, 0.25, 0.25))
    second = chronological_split(shuffled, SplitFractions(0.5, 0.25, 0.25))

    for name in ("train", "validation", "test"):
        assert set(first.frames[name].index) == set(second.frames[name].index)  # type: ignore[index]


@pytest.mark.unit
@pytest.mark.parametrize(
    "fractions",
    [
        pytest.param(SplitFractions(0.5, 0.3, 0.3), id="sum-above-one"),
        pytest.param(SplitFractions(0.5, 0.3, 0.1), id="sum-below-one"),
        pytest.param(SplitFractions(1.0, 0.0, 0.0), id="zero-partition"),
        pytest.param(SplitFractions(-0.2, 0.6, 0.6), id="negative-fraction"),
    ],
)
def test_invalid_fractions_fail_clearly(fractions: SplitFractions, make_transactions) -> None:
    with pytest.raises(SplitError, match="fraction"):
        chronological_split(make_transactions(rows=50), fractions)


@pytest.mark.unit
def test_missing_required_column_fails(make_transactions) -> None:
    frame = make_transactions(rows=30).drop(columns=[LABEL_COLUMN])
    with pytest.raises(SplitError, match="missing required column"):
        chronological_split(frame)


@pytest.mark.unit
def test_missing_or_non_finite_time_fails(make_transactions) -> None:
    frame = make_transactions(rows=30)
    frame[TIME_COLUMN] = frame[TIME_COLUMN].astype(float)
    frame.loc[3, TIME_COLUMN] = np.nan
    with pytest.raises(SplitError, match="missing value"):
        chronological_split(frame)

    frame = make_transactions(rows=30)
    frame[TIME_COLUMN] = frame[TIME_COLUMN].astype(float)
    frame.loc[3, TIME_COLUMN] = np.inf
    with pytest.raises(SplitError, match="non-finite"):
        chronological_split(frame)


@pytest.mark.unit
def test_empty_frame_fails() -> None:
    with pytest.raises(SplitError, match="empty"):
        chronological_split(pd.DataFrame({TIME_COLUMN: [], LABEL_COLUMN: []}))


@pytest.mark.unit
def test_duplicate_index_labels_fail(make_transactions) -> None:
    frame = make_transactions(rows=30)
    frame.index = [0] * len(frame)
    with pytest.raises(SplitError, match="not unique"):
        chronological_split(frame)


@pytest.mark.unit
def test_single_timestamp_frame_cannot_be_split(make_transactions) -> None:
    frame = make_transactions(rows=30)
    frame[TIME_COLUMN] = 100.0
    with pytest.raises(SplitError, match="boundar|timestamp"):
        chronological_split(frame)


@pytest.mark.unit
def test_split_config_file_loads_documented_fractions() -> None:
    config = load_split_config(CONFIG_PATH)
    assert config.time_column == TIME_COLUMN
    assert config.label_column == LABEL_COLUMN
    assert config.fractions.train == pytest.approx(0.60)
    assert config.fractions.validation == pytest.approx(0.20)
    assert config.fractions.test == pytest.approx(0.20)


@pytest.mark.unit
def test_invalid_split_config_fails_clearly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(SplitError, match="not found"):
        load_split_config(missing)

    bad_fractions = tmp_path / "bad.yaml"
    bad_fractions.write_text(
        "fractions:\n  train: 0.9\n  validation: 0.9\n  test: 0.2\n", encoding="utf-8"
    )
    with pytest.raises(SplitError, match="sum to 1.0"):
        load_split_config(bad_fractions)

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(
        "fractions:\n  train: 0.6\n  validation: 0.2\n  test: 0.2\nseed: 1\n", encoding="utf-8"
    )
    with pytest.raises(SplitError, match="unknown split-configuration key"):
        load_split_config(unknown_key)

    missing_partition = tmp_path / "partial.yaml"
    missing_partition.write_text("fractions:\n  train: 0.6\n  validation: 0.4\n", encoding="utf-8")
    with pytest.raises(SplitError, match="missing fraction"):
        load_split_config(missing_partition)
