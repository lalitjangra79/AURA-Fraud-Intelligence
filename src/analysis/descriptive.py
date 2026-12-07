"""Descriptive statistics used by ``notebooks/01_eda.ipynb``.

Every function here is a pure transform: it takes a transaction frame and returns a value or a
new frame. Nothing is mutated, no file is written and no model is fitted, which keeps the
notebooks reproducible and makes each quantity testable on small synthetic fixtures.

Column names come from :mod:`src.ingestion.schema` rather than string literals, so a change to
the dataset contract is a one-file change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from src.ingestion.schema import AMOUNT_COLUMN, LABEL_COLUMN, TIME_COLUMN

logger = logging.getLogger(__name__)

SECONDS_PER_HOUR: Final[int] = 3_600
SECONDS_PER_DAY: Final[int] = 86_400
HOURS_PER_DAY: Final[int] = 24

#: Quantiles reported in amount summaries. Chosen to expose both tails of an extremely
#: right-skewed distribution without printing every decile.
DEFAULT_QUANTILES: Final[tuple[float, ...]] = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)

#: Labels used in the output tables. ``legitimate``/``fraud`` are clearer in a report than 0/1.
LEGITIMATE_LABEL: Final[str] = "legitimate"
FRAUD_LABEL: Final[str] = "fraud"
ALL_LABEL: Final[str] = "all"


@dataclass(frozen=True)
class ClassBalance:
    """Counts and rates of the binary label.

    Attributes:
        legitimate: Number of rows with ``Class == 0``.
        fraud: Number of rows with ``Class == 1``.
    """

    legitimate: int
    fraud: int

    @property
    def total(self) -> int:
        """Total number of rows."""
        return self.legitimate + self.fraud

    @property
    def fraud_rate(self) -> float:
        """Fraction of rows that are fraud, in ``[0, 1]``.

        Returns ``nan`` for an empty frame rather than dividing by zero.
        """
        if self.total == 0:
            return float("nan")
        return self.fraud / self.total

    @property
    def imbalance_ratio(self) -> float:
        """Legitimate rows per fraud row.

        Returns ``inf`` when there is no fraud, and ``nan`` for an empty frame: both are honest
        descriptions of an unusable denominator, and callers are expected to check.
        """
        if self.total == 0:
            return float("nan")
        if self.fraud == 0:
            return float("inf")
        return self.legitimate / self.fraud

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary, suitable for a manifest or a report."""
        return {
            "total": self.total,
            "legitimate": self.legitimate,
            "fraud": self.fraud,
            "fraud_rate": self.fraud_rate,
            "fraud_percentage": self.fraud_rate * 100.0,
            "imbalance_ratio_legitimate_per_fraud": self.imbalance_ratio,
        }


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise a clear error when ``frame`` lacks one of ``columns``."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Frame is missing required columns {missing}. "
            "Load it with src.ingestion.loader.load_raw_transactions."
        )


def class_balance(frame: pd.DataFrame) -> ClassBalance:
    """Count legitimate and fraudulent rows.

    Args:
        frame: Transaction frame containing ``Class``.

    Returns:
        A :class:`ClassBalance` with the counts read from the data.

    Raises:
        ValueError: If ``Class`` is absent or contains values outside ``{0, 1}``.
    """
    _require_columns(frame, (LABEL_COLUMN,))
    counts = frame[LABEL_COLUMN].value_counts(dropna=False)
    unexpected = {value for value in counts.index if value not in (0, 1)}
    if unexpected:
        raise ValueError(f"Label column contains non-binary values: {sorted(unexpected)}")
    return ClassBalance(
        legitimate=int(counts.get(0, 0)),
        fraud=int(counts.get(1, 0)),
    )


def numeric_overview(frame: pd.DataFrame) -> pd.DataFrame:
    """Profile every numeric column: dtype, completeness and range.

    Args:
        frame: Any frame; an empty or non-numeric frame yields an empty table.

    Returns:
        One row per numeric column, indexed by column name, with columns ``dtype``,
        ``non_null``, ``missing``, ``missing_pct``, ``unique``, ``min``, ``max``, ``mean`` and
        ``std``.
    """
    numeric = frame.select_dtypes(include=[np.number])
    rows: dict[str, dict[str, Any]] = {}
    total = len(frame)
    for column in numeric.columns:
        series = numeric[column]
        missing = int(series.isna().sum())
        rows[str(column)] = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": missing,
            "missing_pct": (missing / total * 100.0) if total else 0.0,
            "unique": int(series.nunique(dropna=True)),
            "min": series.min(),
            "max": series.max(),
            "mean": series.mean(),
            "std": series.std(),
        }
    overview = pd.DataFrame.from_dict(rows, orient="index")
    overview.index.name = "column"
    return overview


def describe_by_class(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Summarise numeric columns separately for legitimate and fraudulent rows.

    Args:
        frame: Transaction frame containing ``Class``.
        columns: Columns to describe. Defaults to every numeric column except ``Class``.

    Returns:
        A frame indexed by ``Class`` with the usual count/mean/std/min/quartile/max statistics
        for each requested column (a ``column``/``statistic`` level-1 column index).
    """
    _require_columns(frame, (LABEL_COLUMN,))
    if columns is None:
        columns = [str(column) for column in frame.select_dtypes(include=[np.number]).columns]
        columns = [column for column in columns if column != LABEL_COLUMN]
    if not columns:
        return pd.DataFrame()
    return frame.groupby(LABEL_COLUMN)[columns].describe().T


def _quantile_row(values: np.ndarray, quantiles: tuple[float, ...]) -> dict[str, float]:
    """Return ``{"q01": ..., ...}`` quantile columns for a 1-D array."""
    if values.size == 0:
        return {f"q{int(round(q * 100)):02d}": float("nan") for q in quantiles}
    computed = np.quantile(values, quantiles)
    return {
        f"q{int(round(q * 100)):02d}": float(value)
        for q, value in zip(quantiles, computed, strict=True)
    }


def amount_summary_by_class(
    frame: pd.DataFrame,
    *,
    column: str = AMOUNT_COLUMN,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Summarise transaction amounts for each class, plus the pooled distribution.

    Args:
        frame: Transaction frame containing ``column`` and ``Class``.
        column: Amount column to summarise.
        quantiles: Quantiles to report, defaulting to :data:`DEFAULT_QUANTILES`.

    Returns:
        A frame indexed by ``legitimate``, ``fraud`` and ``all`` with count, mean, standard
        deviation, minimum, quantiles and maximum.
    """
    _require_columns(frame, (column, LABEL_COLUMN))

    groups: dict[str, np.ndarray] = {
        LEGITIMATE_LABEL: frame.loc[frame[LABEL_COLUMN] == 0, column].to_numpy(dtype=float),
        FRAUD_LABEL: frame.loc[frame[LABEL_COLUMN] == 1, column].to_numpy(dtype=float),
        ALL_LABEL: frame[column].to_numpy(dtype=float),
    }

    rows: dict[str, dict[str, float]] = {}
    for name, values in groups.items():
        finite = values[np.isfinite(values)]
        rows[name] = {
            "count": float(finite.size),
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "std": float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan"),
            "min": float(np.min(finite)) if finite.size else float("nan"),
            **_quantile_row(finite, quantiles),
            "max": float(np.max(finite)) if finite.size else float("nan"),
        }

    summary = pd.DataFrame.from_dict(rows, orient="index")
    summary.index.name = "class"
    return summary


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive wall-clock features from ``Time`` without touching the input frame.

    ``Time`` in this dataset is *seconds elapsed since the first recorded transaction*, not a
    Unix timestamp, so the derived hour is only meaningful relative to the start of the captured
    window. That limitation is documented in ``docs/DATA_NOTES.md``.

    Args:
        frame: Transaction frame containing ``Time``.

    Returns:
        A copy of ``frame`` with three added integer/float columns: ``elapsed_hours``,
        ``hour_of_day`` (0-23) and ``day_index`` (0-based day within the capture window).
    """
    _require_columns(frame, (TIME_COLUMN,))
    enriched = frame.copy()
    seconds = enriched[TIME_COLUMN].to_numpy(dtype=float)
    enriched["elapsed_hours"] = seconds / SECONDS_PER_HOUR
    enriched["hour_of_day"] = ((seconds // SECONDS_PER_HOUR).astype(np.int64)) % HOURS_PER_DAY
    enriched["day_index"] = (seconds // SECONDS_PER_DAY).astype(np.int64)
    return enriched


def hourly_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction count, fraud count and fraud rate per hour of day.

    All 24 hours are always present, including hours with no transactions, so that a chart does
    not silently drop empty periods.

    Args:
        frame: Transaction frame containing ``Time``, ``Class`` and ``Amount``.

    Returns:
        A frame indexed 0-23 with columns ``transactions``, ``frauds``, ``fraud_rate``,
        ``amount_total`` and ``amount_mean``.
    """
    enriched = add_time_features(frame)
    grouped = enriched.groupby("hour_of_day", observed=True)
    profile = pd.DataFrame(
        {
            "transactions": grouped.size(),
            "frauds": grouped[LABEL_COLUMN].sum(),
            "amount_total": grouped[AMOUNT_COLUMN].sum(),
            "amount_mean": grouped[AMOUNT_COLUMN].mean(),
        }
    ).reindex(range(HOURS_PER_DAY))
    profile[["transactions", "frauds", "amount_total"]] = profile[
        ["transactions", "frauds", "amount_total"]
    ].fillna(0)
    profile["transactions"] = profile["transactions"].astype(np.int64)
    profile["frauds"] = profile["frauds"].astype(np.int64)
    profile["fraud_rate"] = np.where(
        profile["transactions"] > 0, profile["frauds"] / profile["transactions"], np.nan
    )
    profile.index.name = "hour_of_day"
    return profile


def day_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction count, fraud count and fraud rate per day of the capture window.

    Args:
        frame: Transaction frame containing ``Time`` and ``Class``.

    Returns:
        A frame indexed by ``day_index`` with ``transactions``, ``frauds`` and ``fraud_rate``.
    """
    enriched = add_time_features(frame)
    grouped = enriched.groupby("day_index", observed=True)
    profile = pd.DataFrame({"transactions": grouped.size(), "frauds": grouped[LABEL_COLUMN].sum()})
    profile["fraud_rate"] = profile["frauds"] / profile["transactions"]
    profile.index.name = "day_index"
    return profile


def duplicate_summary(frame: pd.DataFrame) -> dict[str, int]:
    """Count fully duplicated rows *without* removing them.

    Duplicates are preserved on purpose: the raw data is read-only and silently dropping rows
    would change the measured fraud rate. This function reports the size of the problem so the
    decision can be made explicitly in the preprocessing phase.

    Args:
        frame: Any transaction frame.

    Returns:
        Mapping with ``duplicate_rows`` (extra copies beyond the first), ``duplicate_groups``
        (distinct row values that occur more than once) and ``duplicated_fraud_rows`` (extra
        copies whose label is fraud).
    """
    duplicated = frame.duplicated(keep="first")
    fraud_mask = frame[LABEL_COLUMN] == 1 if LABEL_COLUMN in frame.columns else None
    duplicated_fraud = int((duplicated & fraud_mask).sum()) if fraud_mask is not None else 0
    return {
        "duplicate_rows": int(duplicated.sum()),
        "duplicate_groups": int(frame.duplicated(keep=False).sum() - duplicated.sum()),
        "duplicated_fraud_rows": duplicated_fraud,
    }


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Report missing values per column.

    Args:
        frame: Any transaction frame.

    Returns:
        One row per column that has at least one missing value, with ``missing`` and
        ``missing_pct``; an empty frame when the data is complete.
    """
    missing = frame.isna().sum()
    missing = missing[missing > 0]
    summary = pd.DataFrame(
        {
            "missing": missing.astype(int),
            "missing_pct": (missing / max(len(frame), 1) * 100.0).round(6),
        }
    )
    summary.index.name = "column"
    return summary


def label_correlation(
    frame: pd.DataFrame,
    *,
    method: Literal["pearson", "kendall", "spearman"] = "spearman",
    columns: list[str] | None = None,
) -> pd.Series:
    """Correlate every numeric feature with the binary label.

    Spearman is the default because it is rank-based: the PCA components are roughly symmetric
    but ``Amount`` is heavily skewed, and a Pearson coefficient would be dominated by a handful
    of extreme values. With a binary label, a rank correlation still measures how consistently
    one class sits above the other, which is exactly what a tree model can exploit.

    Args:
        frame: Transaction frame containing ``Class``.
        method: ``"spearman"`` (default), ``"pearson"`` or ``"kendall"``.
        columns: Features to correlate. Defaults to all numeric columns except ``Class``.

    Returns:
        Series indexed by feature, sorted by absolute correlation descending.
    """
    _require_columns(frame, (LABEL_COLUMN,))
    if columns is None:
        columns = [
            str(column)
            for column in frame.select_dtypes(include=[np.number]).columns
            if column != LABEL_COLUMN
        ]
    if not columns:
        return pd.Series(dtype=float)

    correlations = {
        column: frame[column].corr(frame[LABEL_COLUMN], method=method) for column in columns
    }
    series = pd.Series(correlations, dtype=float)
    series.index.name = "feature"
    series.name = f"{method}_correlation_with_label"
    return series.reindex(series.abs().sort_values(ascending=False).index)


def correlation_matrix(
    frame: pd.DataFrame,
    *,
    method: Literal["pearson", "kendall", "spearman"] = "spearman",
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute a feature-by-feature correlation matrix.

    Args:
        frame: Transaction frame.
        method: ``"spearman"`` (default), ``"pearson"`` or ``"kendall"``.
        columns: Features to include. Defaults to all numeric columns except ``Class``.

    Returns:
        Square correlation matrix, or an empty frame when fewer than two columns are available.
    """
    if columns is None:
        columns = [
            str(column)
            for column in frame.select_dtypes(include=[np.number]).columns
            if column != LABEL_COLUMN
        ]
    if len(columns) < 2:
        return pd.DataFrame()
    return frame[columns].corr(method=method)


def outlier_summary(
    frame: pd.DataFrame,
    *,
    column: str = AMOUNT_COLUMN,
    iqr_multiplier: float = 1.5,
) -> dict[str, float]:
    """Describe outliers of one column using the Tukey (IQR) rule.

    Outliers are *counted, never removed*. For fraud detection the outliers are frequently the
    signal, so the analysis reports them and the modelling phase decides what to do.

    Args:
        frame: Transaction frame containing ``column`` (and ``Class`` for the fraud share).
        column: Column to analyse.
        iqr_multiplier: Fence distance in IQRs; ``1.5`` is the Tukey convention, ``3.0`` the
            "extreme" convention.

    Returns:
        Mapping with the fences, the number and share of rows outside them, and — when
        ``Class`` is present — the fraud rate inside the outlier band versus the rest.
    """
    _require_columns(frame, (column,))
    values = frame[column].to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "count": 0.0,
            "lower_fence": float("nan"),
            "upper_fence": float("nan"),
            "outliers": 0.0,
            "outlier_pct": float("nan"),
        }

    q1, q3 = np.quantile(finite, [0.25, 0.75])
    iqr = q3 - q1
    lower = float(q1 - iqr_multiplier * iqr)
    upper = float(q3 + iqr_multiplier * iqr)
    mask = (values < lower) | (values > upper)
    result: dict[str, float] = {
        "count": float(finite.size),
        "lower_fence": lower,
        "upper_fence": upper,
        "outliers": float(mask.sum()),
        "outlier_pct": float(mask.mean() * 100.0),
    }

    if LABEL_COLUMN in frame.columns:
        labels = frame[LABEL_COLUMN].to_numpy()
        outlier_labels = labels[mask]
        inlier_labels = labels[~mask]
        result["fraud_rate_in_outliers"] = (
            float(outlier_labels.mean()) if outlier_labels.size else float("nan")
        )
        result["fraud_rate_in_inliers"] = (
            float(inlier_labels.mean()) if inlier_labels.size else float("nan")
        )
    return result


def outlier_counts(
    frame: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Count IQR outliers for several columns, for the Phase 3 outlier audit.

    Args:
        frame: Transaction frame.
        columns: Columns to audit. Defaults to all numeric columns except ``Class``.
        iqr_multiplier: Fence distance in IQRs.

    Returns:
        One row per column with ``outliers``, ``outlier_pct`` and — when ``Class`` is present —
        ``fraud_rate_in_outliers``.
    """
    if columns is None:
        columns = [
            str(column)
            for column in frame.select_dtypes(include=[np.number]).columns
            if column != LABEL_COLUMN
        ]
    rows: dict[str, dict[str, float]] = {}
    for column in columns:
        summary = outlier_summary(frame, column=column, iqr_multiplier=iqr_multiplier)
        rows[column] = {key: value for key, value in summary.items() if key != "count"}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "feature"
    return table.sort_values("outlier_pct", ascending=False)
