"""Model metadata and metrics routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from api.db import models
from api.db.session import get_db
from api.services.model_service import get_model_service

router = APIRouter(tags=["models"])


@router.get("/api/models")
def list_models(db: Any = Depends(get_db)) -> dict[str, Any]:
    """List model versions, including the active frozen model."""
    model = get_model_service()
    items = db.query(models.ModelMetadata).all()
    return {
        "active_model_version": model.model_version if model.is_loaded else None,
        "threshold": model.threshold if model.is_loaded else None,
        "versions": [
            {
                "id": item.id,
                "model_version": item.model_version,
                "algorithm": item.algorithm,
                "threshold": item.threshold,
                "active": item.active,
                "created_at": item.created_at.isoformat(),
            }
            for item in items
        ],
    }


@router.get("/api/models/metrics")
def model_metrics() -> dict:
    """Return frozen Phase 7 historical test metrics plus model info."""
    report_path = Path("docs/reports/final_test_evaluation.json")
    payload: dict = {}
    if report_path.is_file():
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    model = get_model_service()
    return {
        "model_version": model.model_version,
        "algorithm": "xgboost",
        "frozen_threshold": model.threshold,
        "historical_test_evaluation": payload,
        "note": "Metrics are historical final test evaluation results, not live performance.",
    }
