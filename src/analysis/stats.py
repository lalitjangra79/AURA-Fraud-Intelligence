"""Statistical comparisons used by ``notebooks/02_statistics.ipynb``.

The dataset has ~0.17% positives, heavy ties (``Amount`` is reported to two decimals and the PCA
components are rounded) and strongly non-normal marginals, so the defaults here are deliberately
non-parametric:

* **Mann-Whitney U** for a location shift between fraudulent and legitimate values, with the
  asymptotic p-value because ties make the exact distribution invalid.
* **Cliff's delta** as the matching effect size; it is the probability-of-superiority measure
  implied by the U statistic, so significance and effect size come from the same test.
* **Benjamini-Hochberg** false-discovery-rate correction, because 30 features are tested at once
  and uncorrected p-values would manufacture "findings" by construction.

Nothing here trains a model or splits the data; these are descriptive comparisons only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.ingestion.schema import LABEL_COLUMN

logger = logging.getLogger(__name__)

#: Two-sided standard-normal quantile for a 95% interval.
Z_95: Final[float] = 1.959963984540054


@dataclass(frozen=True)
class ProportionInterval:
    """An estimated proportion with an interval.

    Attributes:
        estimate: Observed proportion.
        lower: Lower bound.
        upper: Upper bound.
        confidence: Confidence level that produced the bounds, as a fraction.
    """

    estimate: float
    lower: float
    upper: float
    confidence: float = 0.95

    def as_dict(self) -> dict[str, float]:
        """Return a JSON-serialisable representation."""
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ChiSquareResult:
    """Outcome of a chi-square test of independence.

    Attributes:
        statistic: Chi-square statistic.
        p_value: Two-sided p-value.
        dof: Degrees of freedom.
        cramers_v: Effect size in ``[0, 1]``; ``0`` means no association.
        n: Number of observations in the table.
    """

    statistic: float
    p_value: float
    dof: int
    cramers_v: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-serialisable representation."""
        return {
            "statistic": self.statistic,
            "p_value": self.p_value,
            "dof": self.dof,
            "cramers_v": self.cramers_v,
            "n": self.n,
        }


@dataclass(frozen=True)
class FeatureComparison:
    """Fraud-versus-legitimate comparison for a single feature.

    Attributes:
        feature: Column name.
        legitimate_n: Number of legitimate values used.
        fraud_n: Number of fraudulent values used.
        legitimate_median: Median of the legitimate values.
        fraud_median: Median of the fraudulent values.
        legitimate_mean: Mean of the legitimate values.
        fraud_mean: Mean of the fraudulent values.
        u_statistic: Mann-Whitney U statistic (for the legitimate sample).
        p_value: Asymptotic two-sided p-value; ``nan`` when a group is empty.
        cliffs_delta: Effect size in ``[-1, 1]``; positive means fraud values tend to be larger.
        cohens_d: Standardised mean difference; ``nan`` when the pooled spread is zero.
    """

    feature: str
    legitimate_n: int
    fraud_n: int
    legitimate_median: float
    fraud_median: float
    legitimate_mean: float
    fraud_mean: float
    u_statistic: float
    p_value: float
    cliffs_delta: float
    cohens_d: float
    q_value: float = field(default=float("nan"))

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "feature": self.feature,
            "legitimate_n": self.legitimate_n,
            "fraud_n": self.fraud_n,
            "legitimate_median": self.legitimate_median,
            "fraud_median": self.fraud_median,
            "legitimate_mean": self.legitimate_mean,
            "fraud_mean": self.fraud_mean,
            "u_statistic": self.u_statistic,
            "p_value": self.p_value,
            "cliffs_delta": self.cliffs_delta,
            "cohens_d": self.cohens_d,
            "q_value": self.q_value,
        }


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
    z: float = Z_95,
) -> ProportionInterval:
    """Wilson score interval for a binomial proportion.

    The normal approximation is unusable at 0.17%: with a few hundred positives it produces
    negative lower bounds. The Wilson interval stays inside ``[0, 1]`` and keeps sensible
    coverage at small counts, so it is the right tool for "confidence interval on the fraud
    rate".

    Args:
        successes: Number of positive observations.
        total: Number of observations.
        confidence: Confidence level, recorded on the result.
        z: Standard-normal quantile matching ``confidence`` (default 95%).

    Returns:
        A :class:`ProportionInterval`.

    Raises:
        ValueError: If ``total`` is not positive or ``successes`` is outside ``[0, total]``.
    """
    if total <= 0:
        raise ValueError("total must be positive to compute a proportion interval")
    if not 0 <= successes <= total:
        raise ValueError(f"successes ({successes}) must be between 0 and total ({total})")

    p = successes / total
    denominator = 1.0 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    margin = (z / denominator) * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return ProportionInterval(
        estimate=p,
        lower=float(max(0.0, centre - margin)),
        upper=float(min(1.0, centre + margin)),
        confidence=confidence,
    )


def cohens_d(
    group_a: np.ndarray | pd.Series,
    group_b: np.ndarray | pd.Series,
    *,
    ddof: int = 1,
) -> float:
    """Standardised mean difference ``(mean_a - mean_b) / pooled_std``.

    Args:
        group_a: First sample.
        group_b: Second sample.
        ddof: Delta degrees of freedom for the standard deviations.

    Returns:
        Cohen's d, or ``nan`` when either sample is empty or the pooled spread is zero (the
        effect size is undefined, not zero).
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")

    pooled = np.sqrt(
        ((a.size - 1) * np.var(a, ddof=ddof) + (b.size - 1) * np.var(b, ddof=ddof))
        / (a.size + b.size - 2)
    )
    if pooled == 0.0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled)


def cliffs_delta(group_a: np.ndarray | pd.Series, group_b: np.ndarray | pd.Series) -> float:
    """Cliff's delta effect size from the Mann-Whitney U statistic.

    ``delta = 2U / (n_a * n_b) - 1``, which is the difference between the probability that a
    random value from ``a`` exceeds a random value from ``b`` and the reverse probability. It is
    robust to non-normality and heavy ties, and it is reported on the same scale as the test
    statistic used to obtain the p-value.

    Args:
        group_a: First sample.
        group_b: Second sample.

    Returns:
        A value in ``[-1, 1]``; positive means ``a`` tends to be larger. ``nan`` when either
        sample is empty.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")

    statistic, _ = scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    return float(2.0 * statistic / (a.size * b.size) - 1.0)


def interpret_cohens_d(value: float) -> str:
    """Map a Cohen's d magnitude to the conventional verbal label.

    Args:
        value: Cohen's d.

    Returns:
        ``"undefined"``, ``"negligible"``, ``"small"``, ``"medium"`` or ``"large"``.
    """
    magnitude = abs(value)
    if not np.isfinite(magnitude):
        return "undefined"
    if magnitude < 0.2:
        return "negligible"
    if magnitude < 0.5:
        return "small"
    if magnitude < 0.8:
        return "medium"
    return "large"


def interpret_cliffs_delta(value: float) -> str:
    """Map a Cliff's delta magnitude to the conventional verbal label.

    Uses the thresholds popularised by Romano et al. (``0.147`` small, ``0.33`` medium,
    ``0.474`` large), which are the usual choice for ordinal/rank-based effect sizes.

    Args:
        value: Cliff's delta.

    Returns:
        ``"undefined"``, ``"negligible"``, ``"small"``, ``"medium"`` or ``"large"``.
    """
    magnitude = abs(value)
    if not np.isfinite(magnitude):
        return "undefined"
    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"
    return "large"


def mann_whitney(
    group_a: np.ndarray | pd.Series,
    group_b: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test with the asymptotic (tie-corrected) p-value.

    Args:
        group_a: First sample.
        group_b: Second sample.

    Returns:
        ``(u_statistic, p_value)``; ``(nan, nan)`` when either sample is empty.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan")
    result = scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    return float(result.statistic), float(result.pvalue)


def chi_square_independence(
    table: np.ndarray,
    *,
    correction: bool = False,
) -> ChiSquareResult:
    """Chi-square test of independence on a contingency table, with Cramér's V.

    ``correction=False`` is the default because the tables used in Phase 3 are larger than
    2x2, where Yates' continuity correction does not apply.

    Args:
        table: 2-D array of non-negative counts.
        correction: Apply Yates' continuity correction (2x2 tables only).

    Returns:
        A :class:`ChiSquareResult`.

    Raises:
        ValueError: If the table is not 2-D, contains negative values, or has fewer than two
            rows or columns.
    """
    counts = np.asarray(table, dtype=float)
    if counts.ndim != 2:
        raise ValueError("contingency table must be two-dimensional")
    if (counts < 0).any():
        raise ValueError("contingency table must contain non-negative counts")
    if min(counts.shape) < 2:
        raise ValueError("contingency table needs at least two rows and two columns")

    statistic, p_value, dof, _ = scipy_stats.chi2_contingency(
        counts, correction=correction, lambda_=None
    )
    n = float(counts.sum())
    denominator = n * (min(counts.shape) - 1)
    cramers_v = float(np.sqrt(statistic / denominator)) if denominator > 0 else float("nan")
    return ChiSquareResult(
        statistic=float(statistic),
        p_value=float(p_value),
        dof=int(dof),
        cramers_v=cramers_v,
        n=int(counts.sum()),
    )


def benjamini_hochberg(p_values: np.ndarray | pd.Series) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), order-preserving.

    With 30 features tested simultaneously at ``alpha = 0.05``, roughly 1.5 false positives are
    expected even when nothing is real. Reporting q-values makes the multiple-testing cost
    explicit instead of hiding it behind a per-test threshold.

    Args:
        p_values: Unadjusted p-values.

    Returns:
        Array of the same length with monotone q-values, clipped to ``[0, 1]``. ``nan`` inputs
        stay ``nan``.

    Raises:
        ValueError: If any p-value is outside ``[0, 1]``.
    """
    values = np.asarray(p_values, dtype=float)
    q_values = np.full(values.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    if finite.size == 0:
        return q_values
    if (finite < 0).any() or (finite > 1).any():
        raise ValueError("p-values must lie in [0, 1]")

    order = np.argsort(finite)
    ranked = finite[order]
    m = finite.size
    adjusted = ranked * m / np.arange(1, m + 1)
    # Enforce monotonicity from the largest p-value downwards.
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    q_values[finite_mask] = restored
    return q_values


def compare_feature(
    frame: pd.DataFrame,
    feature: str,
    *,
    label_column: str = LABEL_COLUMN,
) -> FeatureComparison:
    """Compare one feature between fraudulent and legitimate transactions.

    Args:
        frame: Transaction frame containing ``feature`` and ``label_column``.
        feature: Column to compare.
        label_column: Binary label column.

    Returns:
        A :class:`FeatureComparison`; p-values are ``nan`` when a class is empty.

    Raises:
        KeyError: If ``feature`` or ``label_column`` is absent.
    """
    if feature not in frame.columns:
        raise KeyError(f"Feature {feature!r} is not in the frame")
    if label_column not in frame.columns:
        raise KeyError(f"Label column {label_column!r} is not in the frame")

    legitimate = frame.loc[frame[label_column] == 0, feature].to_numpy(dtype=float)
    fraud = frame.loc[frame[label_column] == 1, feature].to_numpy(dtype=float)
    legitimate = legitimate[np.isfinite(legitimate)]
    fraud = fraud[np.isfinite(fraud)]

    u_statistic, p_value = mann_whitney(legitimate, fraud)
    return FeatureComparison(
        feature=feature,
        legitimate_n=int(legitimate.size),
        fraud_n=int(fraud.size),
        legitimate_median=float(np.median(legitimate)) if legitimate.size else float("nan"),
        fraud_median=float(np.median(fraud)) if fraud.size else float("nan"),
        legitimate_mean=float(np.mean(legitimate)) if legitimate.size else float("nan"),
        fraud_mean=float(np.mean(fraud)) if fraud.size else float("nan"),
        u_statistic=u_statistic,
        p_value=p_value,
        # Fraud sample first, so a positive delta means fraud values tend to be larger.
        cliffs_delta=cliffs_delta(fraud, legitimate),
        cohens_d=cohens_d(fraud, legitimate),
    )


def compare_features(
    frame: pd.DataFrame,
    *,
    features: list[str] | None = None,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    """Run :func:`compare_feature` over many features and apply BH correction.

    Args:
        frame: Transaction frame.
        features: Features to compare. Defaults to every numeric column except the label.
        label_column: Binary label column.

    Returns:
        One row per feature with the comparison statistics plus ``q_value`` and
        ``cliffs_delta_magnitude``, sorted by ``abs(cliffs_delta)`` descending.
    """
    if features is None:
        features = [
            str(column)
            for column in frame.select_dtypes(include=[np.number]).columns
            if column != label_column
        ]

    comparisons = [
        compare_feature(frame, feature, label_column=label_column) for feature in features
    ]
    if not comparisons:
        return pd.DataFrame()

    table = pd.DataFrame([comparison.as_dict() for comparison in comparisons])
    table["q_value"] = benjamini_hochberg(table["p_value"].to_numpy())
    table["cliffs_delta_magnitude"] = [
        interpret_cliffs_delta(value) for value in table["cliffs_delta"]
    ]
    table["cohens_d_magnitude"] = [interpret_cohens_d(value) for value in table["cohens_d"]]
    return table.sort_values("cliffs_delta", key=lambda column: column.abs(), ascending=False)


def bootstrap_mean_interval(
    values: np.ndarray | pd.Series,
    *,
    statistic: str = "median",
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> ProportionInterval:
    """Percentile bootstrap interval for a location statistic of one sample.

    Used for quantities with no closed-form interval, such as the difference in median amount.
    The sampling is seeded, so the reported interval is reproducible.

    Args:
        values: Sample.
        statistic: ``"median"`` or ``"mean"``.
        n_resamples: Number of bootstrap replicates.
        confidence: Confidence level, recorded on the result.
        random_state: Seed for ``numpy.random.default_rng``.

    Returns:
        A :class:`ProportionInterval` whose ``estimate`` is the point statistic (the interval
        bounds are not restricted to ``[0, 1]``, so treat them as a generic interval pair).

    Raises:
        ValueError: For an empty sample, an unknown statistic or non-positive resample count.
    """
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if statistic not in {"median", "mean"}:
        raise ValueError(f"unsupported statistic {statistic!r}; use 'median' or 'mean'")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    reducer = np.median if statistic == "median" else np.mean
    rng = np.random.default_rng(random_state)

    # Resamples are drawn in chunks so that a 284k-row sample does not allocate a
    # (n_resamples x n) index matrix (which would be gigabytes).
    size = int(sample.size)
    chunk = max(1, min(n_resamples, 2_000_000 // size))
    replicates = np.empty(n_resamples, dtype=float)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        draws = rng.integers(0, size, size=(stop - start, size))
        replicates[start:stop] = reducer(sample[draws], axis=1)

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(replicates, [alpha, 1.0 - alpha])
    return ProportionInterval(
        estimate=float(reducer(sample)),
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
    )
