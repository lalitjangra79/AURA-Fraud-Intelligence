"""Tests for pre-split audits and the duplicate policy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN
from src.preprocessing.preprocessor import PreprocessingError
from src.preprocessing.split import SplitFractions, chronological_split
from src.preprocessing.validation import (
    assert_preprocessing_ready,
    audit_frame,
    duplicate_span_report,
)


@pytest.mark.unit
def test_audit_counts_duplicates_without_dropping_them(make_transactions) -> None:
    frame = make_transactions(rows=10)
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    audit = audit_frame(doubled)
    assert audit.rows == 11
    # Phase 2/3 definition: redundant copies, not every row in a duplicate group.
    assert audit.duplicate_rows == 1
    assert audit.duplicate_rows_involved == 2
    assert audit.duplicate_groups == 1
    assert audit.missing_cells == 0
    assert audit.fraud_rows == int((doubled[LABEL_COLUMN] == 1).sum())

    # Duplicates are reported, never blocking.
    assert assert_preprocessing_ready(doubled) == audit


@pytest.mark.unit
def test_blocking_domains_fail_with_actionable_messages(make_transactions) -> None:
    negative = make_transactions(rows=12)
    negative.loc[negative.index[2], AMOUNT_COLUMN] = -3.0
    with pytest.raises(PreprocessingError, match="negative Amount"):
        assert_preprocessing_ready(negative)

    missing = make_transactions(rows=12)
    missing.loc[missing.index[1], "V5"] = np.nan
    with pytest.raises(PreprocessingError, match="missing cell"):
        assert_preprocessing_ready(missing)

    bad_label = make_transactions(rows=12)
    bad_label.loc[bad_label.index[0], LABEL_COLUMN] = 7
    with pytest.raises(PreprocessingError, match="non-binary"):
        assert_preprocessing_ready(bad_label)


@pytest.mark.unit
def test_exact_duplicates_cannot_span_partitions(make_transactions) -> None:
    """Identical rows share a timestamp, so the boundary rule keeps them together."""
    frame = make_transactions(rows=40)
    doubled = pd.concat([frame, frame.iloc[[0, 1]]], ignore_index=True)
    result = chronological_split(doubled, SplitFractions(0.5, 0.25, 0.25))

    report = duplicate_span_report(result)
    assert report.duplicate_rows == audit_frame(doubled).duplicate_rows
    assert report.duplicate_groups >= 1
    assert report.spanning_groups == 0
    assert report.spanning_rows == 0
    assert report.policy == "duplicates_preserved_reported"


@pytest.mark.unit
def test_split_summaries_report_measured_counts_not_assumptions(make_transactions) -> None:
    frame = make_transactions(rows=80, fraud_rows=13)
    result = chronological_split(frame, SplitFractions(0.6, 0.2, 0.2))
    total_fraud = sum(summary.fraud_rows for summary in result.summaries())
    assert total_fraud == int((frame[LABEL_COLUMN] == 1).sum())
    assert all(summary.time_max >= summary.time_min for summary in result.summaries())
    assert [summary.name for summary in result.summaries()] == ["train", "validation", "test"]
    assert result.summaries()[0].time_max < result.summaries()[1].time_min
