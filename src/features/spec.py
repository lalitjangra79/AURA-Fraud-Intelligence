"""Declarative feature allowlist shared by training and serving.

The specification is the single source of truth for *which* columns a model may consume. It is
deliberately explicit: a feature exists only if it is listed here, so the target ``Class`` and
the raw ``Time`` column can never reach a model by accident.

The ``V1..V28`` columns are anonymised PCA-style projections published with the dataset. They
stay identifiable under their source names (``V14`` is still ``V14``) because renaming them
would invent a meaning the data does not have.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd
import yaml

from src.ingestion.schema import (
    AMOUNT_COLUMN,
    LABEL_COLUMN,
    PCA_COLUMNS,
    TIME_COLUMN,
)

FEATURE_SPEC_VERSION: Final[int] = 1
SECONDS_PER_HOUR: Final[int] = 3_600
HOURS_PER_DAY: Final[int] = 24

DEFAULT_FEATURE_CONFIG: Final[Path] = Path("configs/features.yaml")


class FeatureSpecError(ValueError):
    """Raised when a feature specification is malformed or inconsistent."""


@dataclass(frozen=True)
class AmountFeatures:
    """How ``Amount`` becomes model features.

    Attributes:
        source: Raw amount column.
        log1p_column: Stateless ``log1p(Amount)`` feature name.
        scaled_column: Train-fitted z-score of ``log1p(Amount)`` feature name.
        scaler: Scaling strategy identifier recorded for the model bundle.
    """

    source: str
    log1p_column: str
    scaled_column: str
    scaler: str

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-serialisable representation."""
        return {
            "source": self.source,
            "log1p_column": self.log1p_column,
            "scaled_column": self.scaled_column,
            "scaler": self.scaler,
        }


@dataclass(frozen=True)
class TimeFeatures:
    """How elapsed ``Time`` becomes a model feature.

    Only within-day position is exposed. ``day_index`` is deliberately excluded: over a ~48-hour
    file it separates the partitions almost perfectly, so it would encode the split rather than a
    transferable pattern.

    Attributes:
        hour_of_day_column: Feature name for ``(Time // seconds_per_hour) % hours_per_day``.
        seconds_per_hour: Conversion constant.
        hours_per_day: Modulus that wraps elapsed hours into a clock hour.
    """

    hour_of_day_column: str
    seconds_per_hour: int
    hours_per_day: int

    def as_dict(self) -> dict[str, int | str]:
        """Return a JSON-serialisable representation."""
        return {
            "hour_of_day_column": self.hour_of_day_column,
            "seconds_per_hour": self.seconds_per_hour,
            "hours_per_day": self.hours_per_day,
        }


@dataclass(frozen=True)
class FeatureSpec:
    """Explicit allowlist of model inputs, target and exclusions.

    Attributes:
        version: Specification schema version.
        target: Label column (never a feature).
        time_column: Ordering column used by the chronological split.
        passthrough: Observed columns passed through unchanged.
        amount: Amount transformation contract.
        time: Time-derived feature contract.
        excluded: Columns that must not appear in a feature matrix, with the reason documented
            in ``configs/features.yaml``.
    """

    version: int
    target: str
    time_column: str
    passthrough: tuple[str, ...]
    amount: AmountFeatures
    time: TimeFeatures
    excluded: tuple[str, ...]

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Ordered model feature names, exactly as produced by the transformer."""
        return (
            *self.passthrough,
            self.amount.log1p_column,
            self.amount.scaled_column,
            self.time.hour_of_day_column,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the whole specification."""
        return {
            "version": self.version,
            "target": self.target,
            "time_column": self.time_column,
            "passthrough": list(self.passthrough),
            "amount": self.amount.as_dict(),
            "time": self.time.as_dict(),
            "excluded": list(self.excluded),
            "feature_names": list(self.feature_names),
            "feature_count": len(self.feature_names),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureSpec:
        """Build and validate a specification from a mapping.

        Args:
            payload: Parsed YAML/JSON representation.

        Returns:
            The validated specification.

        Raises:
            FeatureSpecError: If required keys are missing, unknown keys are present, or the
                allowlist would leak the target or the raw ordering column.
        """
        if not isinstance(payload, dict):
            raise FeatureSpecError("feature specification must be a mapping")

        allowed = {
            "version",
            "target",
            "time_column",
            "passthrough",
            "amount",
            "time",
            "excluded",
            "feature_names",
            "feature_count",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise FeatureSpecError(
                f"unknown feature-specification key(s): {sorted(unknown)}. "
                f"Allowed keys: {sorted(allowed)}"
            )

        missing = {"version", "target", "time_column", "passthrough", "amount", "time"} - set(
            payload
        )
        if missing:
            raise FeatureSpecError(f"missing feature-specification key(s): {sorted(missing)}")

        amount_payload = _mapping(payload["amount"], "amount")
        time_payload = _mapping(payload["time"], "time")

        amount = AmountFeatures(
            source=_text(amount_payload, "source", "amount"),
            log1p_column=_text(amount_payload, "log1p_column", "amount"),
            scaled_column=_text(amount_payload, "scaled_column", "amount"),
            scaler=_text(amount_payload, "scaler", "amount"),
        )
        time = TimeFeatures(
            hour_of_day_column=_text(time_payload, "hour_of_day_column", "time"),
            seconds_per_hour=_positive_int(time_payload, "seconds_per_hour", "time"),
            hours_per_day=_positive_int(time_payload, "hours_per_day", "time"),
        )

        passthrough_raw = payload["passthrough"]
        if not isinstance(passthrough_raw, list) or not passthrough_raw:
            raise FeatureSpecError("'passthrough' must be a non-empty list of column names")
        passthrough = tuple(str(column) for column in passthrough_raw)

        excluded_raw = payload.get("excluded", [])
        if not isinstance(excluded_raw, list):
            raise FeatureSpecError("'excluded' must be a list of column names")
        excluded = tuple(str(column) for column in excluded_raw)

        spec = cls(
            version=_positive_int(payload, "version", "specification"),
            target=str(payload["target"]),
            time_column=str(payload["time_column"]),
            passthrough=passthrough,
            amount=amount,
            time=time,
            excluded=excluded,
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        """Check internal consistency of the allowlist.

        Raises:
            FeatureSpecError: If the target, ordering column, raw amount or a derived feature
                appears in the model feature list, or if a passthrough name is not a documented
                input column.
        """
        if self.target != LABEL_COLUMN:
            raise FeatureSpecError(
                f"target must be {LABEL_COLUMN!r} for this dataset, found {self.target!r}"
            )
        if self.time_column != TIME_COLUMN:
            raise FeatureSpecError(
                f"time_column must be {TIME_COLUMN!r}, found {self.time_column!r}"
            )
        if self.amount.source != AMOUNT_COLUMN:
            raise FeatureSpecError(
                f"amount.source must be {AMOUNT_COLUMN!r}, found {self.amount.source!r}"
            )

        derived = {
            self.amount.log1p_column,
            self.amount.scaled_column,
            self.time.hour_of_day_column,
        }
        if len(derived) != 3:
            raise FeatureSpecError("derived feature names must be distinct")

        collision = {
            self.target,
            self.time_column,
            self.amount.source,
            *derived,
        } & set(self.passthrough)
        if collision:
            raise FeatureSpecError(
                f"passthrough columns must not include the target, Time, Amount or a derived "
                f"feature; offending: {sorted(collision)}"
            )

        unknown_columns = set(self.passthrough) - set(PCA_COLUMNS)
        if unknown_columns:
            raise FeatureSpecError(
                f"passthrough may only use documented PCA columns; unknown: "
                f"{sorted(unknown_columns)}"
            )

        forbidden = {self.target, self.time_column, self.amount.source} & set(self.feature_names)
        if forbidden:
            raise FeatureSpecError(f"feature list leaks {sorted(forbidden)}")

        for name in (*self.passthrough, *derived):
            if not name:
                raise FeatureSpecError("feature names must be non-empty")

    def validate_feature_frame(self, frame: pd.DataFrame) -> None:
        """Check that ``frame`` holds exactly the allowlisted features and nothing forbidden.

        Args:
            frame: Output of the transformer.

        Raises:
            FeatureSpecError: If a feature is missing, an unexpected column is present, or a
                forbidden column (target, ``Time``, raw ``Amount``) appears.
        """
        expected = set(self.feature_names)
        present = set(map(str, frame.columns))
        missing = expected - present
        unexpected = present - expected
        if missing or unexpected:
            raise FeatureSpecError(
                f"feature frame does not match the specification; "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )


def default_feature_spec() -> FeatureSpec:
    """Return the specification used when no YAML config is supplied."""
    spec = FeatureSpec(
        version=FEATURE_SPEC_VERSION,
        target=LABEL_COLUMN,
        time_column=TIME_COLUMN,
        passthrough=PCA_COLUMNS,
        amount=AmountFeatures(
            source=AMOUNT_COLUMN,
            log1p_column="amount_log1p",
            scaled_column="amount_log1p_scaled",
            scaler="standard",
        ),
        time=TimeFeatures(
            hour_of_day_column="hour_of_day",
            seconds_per_hour=SECONDS_PER_HOUR,
            hours_per_day=HOURS_PER_DAY,
        ),
        excluded=(TIME_COLUMN, AMOUNT_COLUMN, LABEL_COLUMN, "day_index"),
    )
    spec.validate()
    return spec


def load_feature_spec(path: Path | str = DEFAULT_FEATURE_CONFIG) -> FeatureSpec:
    """Read and validate a feature specification from a YAML file.

    Args:
        path: YAML file location.

    Returns:
        The validated specification.

    Raises:
        FeatureSpecError: If the file is missing, is not valid YAML, or fails validation.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise FeatureSpecError(
            f"feature configuration not found: {resolved.resolve()}. "
            "Use configs/features.yaml or pass --feature-config."
        )
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FeatureSpecError(f"invalid YAML in {resolved.resolve()}: {exc}") from exc
    return FeatureSpec.from_dict(payload)


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FeatureSpecError(f"'{context}' must be a mapping")
    return {str(key): item for key, item in value.items()}


def _text(mapping: dict[str, Any], key: str, context: str) -> str:
    if key not in mapping:
        raise FeatureSpecError(f"missing '{context}.{key}'")
    text = str(mapping[key]).strip()
    if not text:
        raise FeatureSpecError(f"'{context}.{key}' must be a non-empty string")
    return text


def _positive_int(mapping: dict[str, Any], key: str, context: str) -> int:
    if key not in mapping:
        raise FeatureSpecError(f"missing '{context}.{key}'")
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FeatureSpecError(f"'{context}.{key}' must be a positive integer, found {value!r}")
    return value
