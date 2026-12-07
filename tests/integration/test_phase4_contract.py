"""Phase 4 contract test against the real dataset, skipped when it is absent.

It asserts the properties Phase 4 promises — chronological partitions, timestamp-disjoint
boundaries, train-only fitting, an allowlisted feature frame — without hardcoding any measured
count, so the test stays valid if the file is replaced by another download.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.features.spec import load_feature_spec
from src.ingestion.loader import load_raw_transactions
from src.ingestion.schema import LABEL_COLUMN, TIME_COLUMN
from src.ingestion.validator import validate_transactions
from src.preprocessing.preprocessor import fit_preprocessor
from src.preprocessing.split import chronological_split, load_split_config
from src.preprocessing.validation import audit_frame, duplicate_span_report

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPO_ROOT / "data" / "raw" / "creditcard.csv"
SPLIT_CONFIG = REPO_ROOT / "configs" / "split.yaml"
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


@pytest.mark.integration
@pytest.mark.slow
def test_phase4_split_and_features_obey_the_leakage_contract() -> None:
    if not DATASET_PATH.is_file():
        pytest.skip(f"real dataset not available at {DATASET_PATH}")

    frame = load_raw_transactions(DATASET_PATH)
    assert validate_transactions(frame).is_valid

    split_config = load_split_config(SPLIT_CONFIG)
    spec = load_feature_spec(FEATURE_CONFIG)
    result = chronological_split(frame, split_config.fractions)

    # Chronological, timestamp-disjoint partitions covering every row exactly once.
    assert result.train[TIME_COLUMN].max() < result.validation[TIME_COLUMN].min()
    assert result.validation[TIME_COLUMN].max() < result.test[TIME_COLUMN].min()
    assert sum(len(partition) for partition in result.frames.values()) == len(frame)
    assert pd.concat(list(result.frames.values())).index.is_unique

    # Exact duplicates share a timestamp, so the boundary rule keeps each group in one partition.
    duplicates = duplicate_span_report(result)
    assert duplicates.duplicate_rows == audit_frame(frame).duplicate_rows
    assert duplicates.spanning_groups == 0

    # Preprocessing is fitted on the training window only and cannot see validation/test.
    fitted = fit_preprocessor(result.train, spec)
    assert fitted.fitted_rows == len(result.train)
    assert fitted.amount_scaler.observations == len(result.train)
    assert fitted.fitted_time_max == float(result.train[TIME_COLUMN].max())

    features = {name: fitted.transform(partition) for name, partition in result.frames.items()}
    for name, matrix in features.items():
        assert tuple(matrix.columns) == spec.feature_names
        assert LABEL_COLUMN not in matrix.columns
        assert len(matrix) == len(result.frames[name])

    # Determinism: refitting on the same training rows reproduces the features exactly.
    again = fit_preprocessor(result.train, spec)
    pd.testing.assert_frame_equal(features["test"], again.transform(result.test))

    # The target carries no information into the feature frame.
    flipped = result.validation.assign(**{LABEL_COLUMN: 1 - result.validation[LABEL_COLUMN]})
    pd.testing.assert_frame_equal(fitted.transform(result.validation), fitted.transform(flipped))
