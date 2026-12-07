"""Load and serve the frozen AURA model bundle."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from api.core.errors import model_not_loaded
from api.core.settings import get_settings
from src.evaluation.calibration import apply_calibrator
from src.models.persistence import BundleError, LoadedBundle, load_bundle
from src.models.trainer import predict_scores, validate_feature_matrix
from src.preprocessing.preprocessor import FittedPreprocessor

logger = logging.getLogger(__name__)

RAW_INPUT_COLUMNS: tuple[str, ...] = (
    "Time",
    "Amount",
    *tuple(f"V{i}" for i in range(1, 29)),
)


@dataclass
class PredictionResult:
    """Result of scoring one transaction."""

    prediction_id: str
    fraud_probability: float
    predicted_class: str
    threshold: float
    model_version: str
    timestamp: str
    shap_contributions: list[dict[str, Any]]


class ModelService:
    """Hold the verified model bundle and scoring state."""

    def __init__(self) -> None:
        self.bundle: LoadedBundle | None = None
        self.preprocessor: FittedPreprocessor | None = None
        self.calibrator: Any = None
        self.feature_names: tuple[str, ...] = ()
        self.threshold: float = 0.449
        self.model_version: str = "unknown"
        self.global_shap: list[dict[str, Any]] = []
        self._loaded: bool = False
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return whether a verified bundle is available."""
        return self._loaded

    @property
    def load_error(self) -> str | None:
        """Return the last load error, if any."""
        return self._load_error

    def load(self) -> None:
        """Load and verify the frozen bundle from disk."""
        settings = get_settings()
        bundle_dir = settings.bundle_dir
        try:
            bundle = load_bundle(bundle_dir)
            metadata = bundle.metadata
            preprocessor = FittedPreprocessor.from_dict(metadata["preprocessor"])
            feature_names = tuple(bundle.feature_names)
            if feature_names != preprocessor.spec.feature_names:
                raise BundleError("feature order mismatch between bundle and preprocessor")

            selected_threshold = float(metadata.get("selected_threshold", 0.449))
            if not math.isclose(selected_threshold, 0.449, rel_tol=0.0, abs_tol=1e-12):
                raise BundleError(f"frozen threshold mismatch: {selected_threshold}")

            calibrator_path = Path(bundle_dir) / "calibrator.joblib"
            calibrator = None
            if calibrator_path.is_file():
                calibrator = joblib.load(calibrator_path)

            global_shap_path = Path(bundle_dir) / "global_shap.json"
            global_shap: list[dict[str, Any]] = []
            if global_shap_path.is_file():
                payload = json.loads(global_shap_path.read_text(encoding="utf-8"))
                ranking = payload.get("ranking", [])
                global_shap = []
                for item in ranking:
                    if isinstance(item, dict):
                        global_shap.append(
                            {
                                "feature": item.get("feature", item.get("name")),
                                "mean_abs_shap": item.get("mean_abs_shap", item.get("value")),
                            }
                        )
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        global_shap.append({"feature": item[0], "mean_abs_shap": item[1]})

            self.bundle = bundle
            self.preprocessor = preprocessor
            self.calibrator = calibrator
            self.feature_names = feature_names
            self.threshold = selected_threshold
            self.model_version = str(metadata.get("model_version", "unknown"))
            self.global_shap = global_shap
            self._loaded = True
            self._load_error = None
            logger.info("loaded model bundle %s version %s", bundle_dir, self.model_version)
        except Exception as exc:  # noqa: BLE001
            self._loaded = False
            self._load_error = str(exc)
            logger.error("failed to load model bundle: %s", exc)

    def _require_loaded(self) -> None:
        if not self._loaded or self.bundle is None or self.preprocessor is None:
            raise model_not_loaded()

    def _frame_from_records(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for record in records:
            row = {column: record[column] for column in RAW_INPUT_COLUMNS}
            rows.append(row)
        frame = pd.DataFrame(rows)
        return frame

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of raw transaction records."""
        self._require_loaded()
        assert self.bundle is not None
        assert self.preprocessor is not None
        frame = self._frame_from_records(records)
        features = self.preprocessor.transform(frame)
        validate_feature_matrix(features, expected_features=self.feature_names, context="scoring")
        raw_scores = predict_scores(
            self.bundle.estimator, features, expected_features=self.feature_names
        )
        if self.calibrator is not None:
            scores = apply_calibrator(self.calibrator, raw_scores)
        else:
            scores = np.asarray(raw_scores, dtype=float)
        import uuid
        from datetime import UTC, datetime

        results: list[dict[str, Any]] = []
        contributions_by_row: list[list[dict[str, Any]]] = [[] for _ in scores]
        try:
            from src.explainability.explainer import compute_shap_values, local_explanations

            shap_values = compute_shap_values(
                self.bundle.estimator, features, feature_names=self.feature_names
            )
            # One batched call instead of one per row: the per-row loop rebuilt the
            # top-k ordering for every record. Output is per row and unchanged.
            local = local_explanations(
                shap_values,
                self.feature_names,
                row_indices=list(range(len(scores))),
                top_k=5,
            )
            contributions_by_row = [item.contributions for item in local]
        except Exception as exc:  # noqa: BLE001
            logger.warning("SHAP computation failed: %s", exc)
            contributions_by_row = [[] for _ in scores]

        for index, score in enumerate(scores):
            predicted_class = "FRAUD" if float(score) >= self.threshold else "LEGITIMATE"
            contributions = contributions_by_row[index] if index < len(contributions_by_row) else []
            results.append(
                {
                    "prediction_id": str(uuid.uuid4()),
                    "fraud_probability": float(score),
                    "predicted_class": predicted_class,
                    "threshold": self.threshold,
                    "model_version": self.model_version,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "shap_contributions": contributions,
                }
            )
        return results


_model_service = ModelService()


def get_model_service() -> ModelService:
    """Return the process-wide model service."""
    return _model_service
