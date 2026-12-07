"""Tests for model bundle persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.features.spec import load_feature_spec
from src.models.base import ModelConfig
from src.models.persistence import (
    ARTIFACT_SECURITY_WARNING,
    BundleError,
    load_bundle,
    save_bundle,
    sha256_file,
    sha256_text,
)
from src.models.trainer import train_and_evaluate
from src.preprocessing.preprocessor import fit_preprocessor
from src.preprocessing.split import SplitFractions, chronological_split

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = REPO_ROOT / "configs" / "features.yaml"


def _train(make_transactions, tmp_path: Path):
    frame = make_transactions(rows=80, fraud_rows=0, step_seconds=10)
    for index in range(0, len(frame), 7):
        frame.loc[index, "Class"] = 1
    spec = load_feature_spec(FEATURE_CONFIG)
    split = chronological_split(frame, SplitFractions(train=0.6, validation=0.2, test=0.2))
    preprocessor = fit_preprocessor(split.train, spec)
    train_features = preprocessor.transform(split.train)
    validation_features = preprocessor.transform(split.validation)
    config = ModelConfig(name="logistic_regression", params={"max_iter": 200}, random_seed=1)
    result = train_and_evaluate(
        config,
        train_features,
        split.train[spec.target],
        validation_features,
        split.validation[spec.target],
    )
    bundle_dir = save_bundle(
        result,
        feature_spec=spec.as_dict(),
        preprocessor_payload=preprocessor.as_dict(),
        dataset_sha256="a" * 64,
        preprocessing_sha256="b" * 64,
        output_dir=tmp_path / "models",
        library_versions={"python": "3.13"},
    )
    return result, bundle_dir, spec, preprocessor, train_features, validation_features


@pytest.mark.unit
def test_save_and_load_round_trip(make_transactions, tmp_path: Path) -> None:
    result, bundle_dir, spec, preprocessor, train_features, validation_features = _train(
        make_transactions, tmp_path
    )
    loaded = load_bundle(bundle_dir)
    assert loaded.feature_names == result.feature_names
    assert loaded.metadata["model_name"] == "logistic_regression"
    assert loaded.metadata["dataset_sha256"] == "a" * 64
    assert loaded.metadata["preprocessing_sha256"] == "b" * 64
    assert loaded.metadata["test_partition_used"] is False
    assert ARTIFACT_SECURITY_WARNING in loaded.metadata["artifact_security"]
    assert (bundle_dir / "model.joblib").is_file()
    assert (bundle_dir / "metadata.json").is_file()


@pytest.mark.unit
def test_loaded_model_reproduces_scores(make_transactions, tmp_path: Path) -> None:
    result, bundle_dir, spec, preprocessor, train_features, validation_features = _train(
        make_transactions, tmp_path
    )
    loaded = load_bundle(bundle_dir)
    from src.models.trainer import predict_scores

    original = predict_scores(
        result.estimator, validation_features, expected_features=result.feature_names
    )
    reloaded = predict_scores(
        loaded.estimator, validation_features, expected_features=loaded.feature_names
    )
    assert np.allclose(original, reloaded)


@pytest.mark.unit
def test_load_missing_bundle_raises(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="missing"):
        load_bundle(tmp_path / "nope")


@pytest.mark.unit
def test_load_rejects_feature_count_mismatch(make_transactions, tmp_path: Path) -> None:
    result, bundle_dir, spec, preprocessor, train_features, validation_features = _train(
        make_transactions, tmp_path
    )
    metadata_path = bundle_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["feature_names"] = metadata["feature_names"][:-1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(BundleError, match="expects"):
        load_bundle(bundle_dir)


@pytest.mark.unit
def test_save_requires_fingerprints(make_transactions, tmp_path: Path) -> None:
    result, bundle_dir, spec, preprocessor, train_features, validation_features = _train(
        make_transactions, tmp_path
    )
    with pytest.raises(BundleError, match="fingerprints are required"):
        save_bundle(
            result,
            feature_spec=spec.as_dict(),
            preprocessor_payload=preprocessor.as_dict(),
            dataset_sha256="",
            preprocessing_sha256="b" * 64,
            output_dir=tmp_path / "models2",
            library_versions={},
        )


@pytest.mark.unit
def test_sha256_helpers(tmp_path: Path) -> None:
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    path = tmp_path / "hello.txt"
    path.write_text("hello", encoding="utf-8")
    assert len(sha256_file(path)) == 64
