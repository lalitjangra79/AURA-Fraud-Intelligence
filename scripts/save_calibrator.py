"""Persist the frozen Phase 7 isotonic calibrator next to the selected model bundle."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from src.evaluation.calibration import fit_isotonic_calibrator
from src.features.spec import load_feature_spec
from src.ingestion.loader import load_raw_transactions
from src.models.persistence import load_bundle
from src.models.trainer import predict_scores, validate_feature_matrix
from src.preprocessing.preprocessor import FittedPreprocessor, transform_frame
from src.preprocessing.split import chronological_split, load_split_config

BUNDLE_DIR = Path("artifacts/models/phase6_selected")
DATA_PATH = Path("data/raw/creditcard.csv")
PHASE4_DIR = Path("data/processed/phase4")


def main() -> int:
    spec = load_feature_spec(PHASE4_DIR / "feature_spec.json")
    preprocessor = FittedPreprocessor.from_dict(
        json.loads((PHASE4_DIR / "preprocessor.json").read_text(encoding="utf-8"))
    )
    bundle = load_bundle(BUNDLE_DIR)
    config = load_split_config(Path("configs/split.yaml"))
    frame = load_raw_transactions(DATA_PATH)
    split = chronological_split(
        frame, config.fractions, time_column=config.time_column, label_column=config.label_column
    )
    train_features = transform_frame(split.train, preprocessor)
    validate_feature_matrix(
        train_features, expected_features=tuple(bundle.feature_names), context="training"
    )
    y_train = np.asarray(split.train[spec.target]).astype(int)
    train_scores = predict_scores(
        bundle.estimator, train_features, expected_features=tuple(bundle.feature_names)
    )
    calibrator = fit_isotonic_calibrator(y_train, train_scores)
    joblib.dump(calibrator, BUNDLE_DIR / "calibrator.joblib")
    print(f"saved {BUNDLE_DIR / 'calibrator.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
