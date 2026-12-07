"""Unit tests for :mod:`src.analysis.stats`.

The samples are small synthetic arrays with hand-checkable answers; no real dataset is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import stats


@pytest.mark.unit
def test_wilson_interval_brackets_the_estimate_and_stays_in_range() -> None:
    interval = stats.wilson_interval(17, 10_000)

    assert interval.estimate == pytest.approx(0.0017)
    assert 0.0 <= interval.lower < interval.estimate < interval.upper <= 1.0
    assert interval.confidence == pytest.approx(0.95)


@pytest.mark.unit
def test_wilson_interval_is_wider_for_smaller_samples() -> None:
    small = stats.wilson_interval(1, 10)
    large = stats.wilson_interval(100, 1_000)

    assert (small.upper - small.lower) > (large.upper - large.lower)


@pytest.mark.unit
@pytest.mark.parametrize("successes,total", [(-1, 10), (11, 10), (0, 0)])
def test_wilson_interval_rejects_impossible_inputs(successes: int, total: int) -> None:
    with pytest.raises(ValueError):
        stats.wilson_interval(successes, total)


@pytest.mark.unit
def test_cohens_d_is_zero_for_identical_samples_and_positive_when_shifted() -> None:
    base = np.array([1.0, 2.0, 3.0, 4.0])

    assert stats.cohens_d(base, base) == pytest.approx(0.0)
    assert stats.cohens_d(base + 5.0, base) > 0.0


@pytest.mark.unit
def test_cohens_d_is_undefined_for_a_single_value() -> None:
    assert np.isnan(stats.cohens_d(np.array([1.0]), np.array([1.0, 2.0])))


@pytest.mark.unit
def test_cliffs_delta_reaches_the_extremes_for_separated_and_identical_samples() -> None:
    higher = np.array([4.0, 5.0, 6.0])
    lower = np.array([1.0, 2.0, 3.0])

    assert stats.cliffs_delta(higher, lower) == pytest.approx(1.0)
    assert stats.cliffs_delta(lower, higher) == pytest.approx(-1.0)
    assert stats.cliffs_delta(lower, lower) == pytest.approx(0.0)


@pytest.mark.unit
def test_mann_whitney_detects_a_clear_separation() -> None:
    u_statistic, p_value = stats.mann_whitney(np.arange(20, 40), np.arange(0, 20))

    assert u_statistic > 0
    assert p_value < 0.001


@pytest.mark.unit
def test_mann_whitney_returns_nan_for_an_empty_sample() -> None:
    u_statistic, p_value = stats.mann_whitney(np.array([]), np.array([1.0, 2.0]))

    assert np.isnan(u_statistic)
    assert np.isnan(p_value)


@pytest.mark.unit
def test_chi_square_independence_reports_effect_size() -> None:
    result = stats.chi_square_independence(np.array([[10, 20], [30, 40]]))

    assert result.dof == 1
    assert result.n == 100
    assert 0.0 <= result.p_value <= 1.0
    assert 0.0 <= result.cramers_v <= 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "table",
    [np.array([1, 2, 3]), np.array([[1, -2], [3, 4]]), np.array([[1, 2]])],
)
def test_chi_square_independence_validates_the_table(table: np.ndarray) -> None:
    with pytest.raises(ValueError):
        stats.chi_square_independence(table)


@pytest.mark.unit
def test_benjamini_hochberg_matches_the_hand_computed_example() -> None:
    adjusted = stats.benjamini_hochberg(np.array([0.01, 0.04]))

    assert adjusted == pytest.approx([0.02, 0.04])


@pytest.mark.unit
def test_benjamini_hochberg_is_monotone_and_preserves_order() -> None:
    adjusted = stats.benjamini_hochberg(np.array([0.04, 0.001, 0.03]))

    assert adjusted[1] <= adjusted[2] <= adjusted[0]
    assert adjusted[1] == pytest.approx(0.003)


@pytest.mark.unit
def test_benjamini_hochberg_rejects_out_of_range_p_values() -> None:
    with pytest.raises(ValueError):
        stats.benjamini_hochberg(np.array([0.5, 1.5]))


@pytest.mark.unit
def test_benjamini_hochberg_keeps_nan_positions() -> None:
    adjusted = stats.benjamini_hochberg(np.array([0.02, np.nan]))

    assert adjusted[0] == pytest.approx(0.02)
    assert np.isnan(adjusted[1])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "label"),
    [
        (0.0, "negligible"),
        (0.1, "negligible"),
        (0.3, "small"),
        (0.6, "medium"),
        (2.0, "large"),
        (float("nan"), "undefined"),
    ],
)
def test_effect_size_labels(value: float, label: str) -> None:
    assert stats.interpret_cohens_d(value) == label


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "label"),
    [(-0.01, "negligible"), (0.2, "small"), (0.4, "medium"), (-0.9, "large")],
)
def test_cliffs_delta_labels(value: float, label: str) -> None:
    assert stats.interpret_cliffs_delta(value) == label


@pytest.mark.unit
def test_compare_features_adds_q_values_and_sorts_by_effect_size() -> None:
    frame = pd.DataFrame(
        {
            "Class": [0, 0, 0, 1, 1, 1],
            "V1": [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
            "V2": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
        }
    )

    table = stats.compare_features(frame)

    assert list(table["feature"])[:2] == ["V1", "V2"]
    assert "q_value" in table.columns
    assert table.loc[table["feature"] == "V1", "cliffs_delta"].iloc[0] == pytest.approx(1.0)
    assert table.loc[table["feature"] == "V1", "cliffs_delta_magnitude"].iloc[0] == "large"


@pytest.mark.unit
def test_compare_feature_rejects_an_unknown_column() -> None:
    frame = pd.DataFrame({"Class": [0, 1], "V1": [1.0, 2.0]})

    with pytest.raises(KeyError):
        stats.compare_feature(frame, "V99")


@pytest.mark.unit
def test_bootstrap_interval_is_seeded_and_contains_the_estimate() -> None:
    values = np.arange(1, 101, dtype=float)

    first = stats.bootstrap_mean_interval(values, random_state=7)
    second = stats.bootstrap_mean_interval(values, random_state=7)

    assert first.estimate == pytest.approx(50.5)
    assert first.lower < first.estimate < first.upper
    assert (first.lower, first.upper) == (second.lower, second.upper)


@pytest.mark.unit
def test_bootstrap_interval_validates_its_arguments() -> None:
    with pytest.raises(ValueError):
        stats.bootstrap_mean_interval(np.array([]))
    with pytest.raises(ValueError):
        stats.bootstrap_mean_interval(np.array([1.0]), statistic="mode")


@pytest.mark.unit
def test_result_dataclasses_serialise_to_plain_dicts() -> None:
    interval = stats.wilson_interval(5, 100).as_dict()
    chi = stats.chi_square_independence(np.array([[5, 5], [5, 5]])).as_dict()
    comparison = stats.compare_feature(
        pd.DataFrame({"Class": [0, 0, 1, 1], "V1": [0.0, 1.0, 2.0, 3.0]}), "V1"
    ).as_dict()

    assert set(interval) == {"estimate", "lower", "upper", "confidence"}
    assert set(chi) == {"statistic", "p_value", "dof", "cramers_v", "n"}
    assert comparison["feature"] == "V1"
    assert comparison["fraud_n"] == 2
