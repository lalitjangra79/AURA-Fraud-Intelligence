"""Persist global SHAP importance for the selected model."""

from __future__ import annotations

import json
from pathlib import Path

from src.explainability.explainer import compute_shap_values, global_importance_from_shap
from src.features.spec import load_feature_spec
from src.ingestion.loader import load_raw_transactions
from src.models.persistence import load_bundle
from src.models.trainer import validate_feature_matrix
from src.preprocessing.preprocessor import FittedPreprocessor, transform_frame
from src.preprocessing.split import chronological_split, load_split_config

BUNDLE_DIR = Path("artifacts/models/phase6_selected")
DATA_PATH = Path("data/raw/creditcard.csv")
PHASE4_DIR = Path("data/processed/phase4")


def main() -> int:
    load_feature_spec(PHASE4_DIR / "feature_spec.json")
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
    estimator = bundle.estimator
    sample = train_features.sample(n=min(2000, len(train_features)), random_state=42)
    shap_values = compute_shap_values(estimator, sample, feature_names=tuple(bundle.feature_names))
    importance = global_importance_from_shap(shap_values, tuple(bundle.feature_names))
    payload = {
        "feature_names": list(importance.feature_names),
        "mean_abs_shap": list(importance.mean_abs_shap),
        "ranking": importance.ranked(),
    }
    (BUNDLE_DIR / "global_shap.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {BUNDLE_DIR / 'global_shap.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
