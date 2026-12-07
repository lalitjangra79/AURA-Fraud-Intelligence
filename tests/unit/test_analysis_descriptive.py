"""Unit tests for :mod:`src.analysis.descriptive`.

Every frame here is small, synthetic and labelled as test data; none of it is the real dataset
and no statistic produced here is published as a dataset finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import descriptive


def _frame(*, rows: int = 6, fraud_rows: int = 2, step: int = 1_800) -> pd.DataFrame:
    """Build a small deterministic frame with a controllable class split."""
    times = [index * step for index in range(rows)]
    amounts = [10.0, 20.0, 30.0, 100.0, 200.0, 400.0][:rows]
    labels = [1 if index >= rows - fraud_rows else 0 for index in range(rows)]
    features = {"V1": [-1.0 + 0.1 * index for index in range(rows)]}
    return pd.DataFrame({"Time": times, "V1": features["V1"], "Amount": amounts, "Class": labels})


@pytest.mark.unit
def test_class_balance_reads_counts_from_the_frame() -> None:
    balance = descriptive.class_balance(_frame(rows=6, fraud_rows=2))

    assert balance.legitimate == 4
    assert balance.fraud == 2
    assert balance.total == 6
    assert balance.fraud_rate == pytest.approx(2 / 6)
    assert balance.imbalance_ratio == pytest.approx(2.0)


@pytest.mark.unit
def test_class_balance_handles_no_fraud_without_dividing_by_zero() -> None:
    balance = descriptive.class_balance(_frame(rows=4, fraud_rows=0))

    assert balance.fraud == 0
    assert balance.fraud_rate == pytest.approx(0.0)
    assert balance.imbalance_ratio == float("inf")


@pytest.mark.unit
def test_class_balance_rejects_a_missing_label() -> None:
    with pytest.raises(ValueError, match="Class"):
        descriptive.class_balance(_frame().drop(columns=["Class"]))


@pytest.mark.unit
def test_class_balance_rejects_non_binary_labels() -> None:
    frame = _frame()
    frame.loc[0, "Class"] = 7
    with pytest.raises(ValueError, match="non-binary"):
        descriptive.class_balance(frame)


@pytest.mark.unit
def test_numeric_overview_reports_completeness_per_column() -> None:
    frame = _frame()
    frame.loc[1, "Amount"] = np.nan

    overview = descriptive.numeric_overview(frame)

    assert list(overview.index) == ["Time", "V1", "Amount", "Class"]
    assert overview.loc["Amount", "missing"] == 1
    assert overview.loc["Amount", "non_null"] == 5
    assert overview.loc["Amount", "missing_pct"] == pytest.approx(100 / 6)


@pytest.mark.unit
def test_amount_summary_by_class_includes_both_classes_and_the_pool() -> None:
    summary = descriptive.amount_summary_by_class(_frame(rows=6, fraud_rows=2))

    assert list(summary.index) == ["legitimate", "fraud", "all"]
    assert summary.loc["fraud", "count"] == 2
    assert summary.loc["legitimate", "count"] == 4
    assert summary.loc["all", "count"] == 6
    assert summary.loc["fraud", "q50"] == pytest.approx(300.0)


@pytest.mark.unit
def test_add_time_features_derives_hour_and_day_without_mutating_input() -> None:
    frame = _frame(rows=3, step=3_600)
    frame.loc[0, "Time"] = 25 * 3_600

    enriched = descriptive.add_time_features(frame)

    assert "hour_of_day" not in frame.columns, "input frame must not be mutated"
    assert enriched.loc[0, "hour_of_day"] == 1
    assert enriched.loc[0, "day_index"] == 1
    assert enriched.loc[1, "hour_of_day"] == 1
    assert enriched.loc[1, "day_index"] == 0
    assert enriched.loc[2, "hour_of_day"] == 2
    assert enriched.loc[2, "day_index"] == 0


@pytest.mark.unit
def test_hourly_profile_always_has_24_rows_and_correct_rates() -> None:
    frame = pd.DataFrame(
        {
            "Time": [0, 60, 3_600, 3_660],
            "Amount": [1.0, 2.0, 3.0, 4.0],
            "Class": [0, 1, 0, 0],
        }
    )

    profile = descriptive.hourly_profile(frame)

    assert len(profile) == 24
    assert profile.loc[0, "transactions"] == 2
    assert profile.loc[0, "frauds"] == 1
    assert profile.loc[0, "fraud_rate"] == pytest.approx(0.5)
    assert profile.loc[1, "transactions"] == 2
    assert profile.loc[1, "frauds"] == 0
    assert profile.loc[5, "transactions"] == 0
    assert np.isnan(profile.loc[5, "fraud_rate"])


@pytest.mark.unit
def test_duplicate_summary_counts_extra_copies_and_preserves_rows() -> None:
    frame = _frame(rows=4, fraud_rows=1)
    frame = pd.concat([frame, frame.iloc[[0]], frame.iloc[[0]]], ignore_index=True)

    summary = descriptive.duplicate_summary(frame)
    total_after = len(frame)

    assert summary["duplicate_rows"] == 2
    assert summary["duplicate_groups"] == 1
    assert summary["duplicated_fraud_rows"] == 0
    assert len(frame) == total_after == 6, "duplicates must not be dropped"


@pytest.mark.unit
def test_missing_summary_lists_only_incomplete_columns() -> None:
    frame = _frame()
    frame.loc[0, "V1"] = np.nan

    summary = descriptive.missing_summary(frame)

    assert list(summary.index) == ["V1"]
    assert summary.loc["V1", "missing"] == 1


@pytest.mark.unit
def test_label_correlation_is_sorted_by_absolute_value() -> None:
    frame = pd.DataFrame({"Class": [0, 0, 1, 1], "strong": [10, 20, 30, 40], "weak": [1, 2, 3, 2]})

    series = descriptive.label_correlation(frame)

    # A binary label always contains tied ranks, so a perfectly monotone feature reaches
    # 2/sqrt(5) rather than 1.0; the ordering is what this test pins down.
    assert series.index[0] == "strong"
    assert series.loc["strong"] == pytest.approx(2 / np.sqrt(5))
    assert abs(series.loc["strong"]) > abs(series.loc["weak"])


@pytest.mark.unit
def test_outlier_summary_uses_tukey_fences_and_reports_fraud_share() -> None:
    frame = pd.DataFrame(
        {
            "Amount": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1_000.0],
            "Class": [0, 0, 0, 0, 0, 0, 0, 0],
        }
    )

    summary = descriptive.outlier_summary(frame)

    assert summary["outliers"] == 1
    assert summary["outlier_pct"] == pytest.approx(12.5)
    assert summary["fraud_rate_in_outliers"] == pytest.approx(0.0)
    assert summary["upper_fence"] < 1_000.0


@pytest.mark.unit
def test_outlier_counts_returns_one_row_per_requested_feature() -> None:
    table = descriptive.outlier_counts(_frame(), columns=["V1", "Amount"])

    assert set(table.index) == {"V1", "Amount"}
    assert "outlier_pct" in table.columns
