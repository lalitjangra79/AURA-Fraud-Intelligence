"""Tests for the declarative feature allowlist."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.features.spec import (
    FeatureSpec,
    FeatureSpecError,
    default_feature_spec,
    load_feature_spec,
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "features.yaml"


@pytest.mark.unit
def test_default_spec_allowlist_is_explicit_and_target_free() -> None:
    spec = default_feature_spec()
    names = spec.feature_names
    assert len(names) == 31
    assert names[:28] == tuple(f"V{index}" for index in range(1, 29))
    assert names[-3:] == ("amount_log1p", "amount_log1p_scaled", "hour_of_day")
    assert spec.target == "Class"
    assert spec.target not in names
    assert spec.time_column not in names
    assert spec.amount.source not in names


@pytest.mark.unit
def test_yaml_config_matches_the_documented_default() -> None:
    loaded = load_feature_spec(CONFIG_PATH)
    assert loaded.feature_names == default_feature_spec().feature_names
    assert loaded.as_dict() == default_feature_spec().as_dict()
    assert "day_index" in loaded.excluded


@pytest.mark.unit
def test_spec_round_trips_through_json() -> None:
    spec = default_feature_spec()
    restored = FeatureSpec.from_dict(json.loads(json.dumps(spec.as_dict())))
    assert restored.as_dict() == spec.as_dict()


@pytest.mark.unit
def test_missing_config_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FeatureSpecError, match="not found"):
        load_feature_spec(tmp_path / "absent.yaml")


@pytest.mark.unit
def test_unknown_or_missing_keys_fail(tmp_path: Path) -> None:
    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["invented_feature"] = "V1"
    with pytest.raises(FeatureSpecError, match="unknown feature-specification key"):
        FeatureSpec.from_dict(payload)

    incomplete = {"version": 1, "target": "Class"}
    with pytest.raises(FeatureSpecError, match="missing feature-specification key"):
        FeatureSpec.from_dict(incomplete)


@pytest.mark.unit
def test_target_or_ordering_column_cannot_be_a_feature() -> None:
    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["passthrough"] = [*payload["passthrough"], "Class"]
    with pytest.raises(FeatureSpecError, match="must not include"):
        FeatureSpec.from_dict(payload)

    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["passthrough"] = [*payload["passthrough"], "Time"]
    with pytest.raises(FeatureSpecError, match="must not include"):
        FeatureSpec.from_dict(payload)


@pytest.mark.unit
def test_undocumented_passthrough_column_is_rejected() -> None:
    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["passthrough"] = [*payload["passthrough"], "customer_id"]
    with pytest.raises(FeatureSpecError, match="documented PCA columns"):
        FeatureSpec.from_dict(payload)


@pytest.mark.unit
def test_feature_frame_validation_catches_missing_extra_and_forbidden() -> None:
    spec = default_feature_spec()
    columns = list(spec.feature_names)
    frame = pd.DataFrame({name: [0.0] for name in columns})
    spec.validate_feature_frame(frame)

    with pytest.raises(FeatureSpecError, match="missing="):
        spec.validate_feature_frame(frame.drop(columns=["V1"]))

    with pytest.raises(FeatureSpecError, match="unexpected="):
        spec.validate_feature_frame(frame.assign(Class=0))

    with pytest.raises(FeatureSpecError, match="unexpected="):
        spec.validate_feature_frame(frame.assign(Time=0.0))


@pytest.mark.unit
def test_invalid_core_columns_are_rejected(tmp_path: Path) -> None:
    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["target"] = "Label"
    with pytest.raises(FeatureSpecError, match="target must be"):
        FeatureSpec.from_dict(payload)

    payload = json.loads(json.dumps(default_feature_spec().as_dict()))
    payload["time_column"] = "timestamp"
    with pytest.raises(FeatureSpecError, match="time_column must be"):
        FeatureSpec.from_dict(payload)

    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("version: [unclosed\n", encoding="utf-8")
    with pytest.raises(FeatureSpecError, match="invalid YAML"):
        load_feature_spec(bad_yaml)
