"""Explainability routes."""

from __future__ import annotations

from fastapi import APIRouter

from api.core.errors import model_not_loaded
from api.services.model_service import get_model_service

router = APIRouter(tags=["explainability"])


@router.get("/api/explainability/global")
def global_explainability() -> dict:
    """Return global SHAP feature importance for the active model."""
    model = get_model_service()
    if not model.is_loaded:
        raise model_not_loaded()
    return {
        "model_version": model.model_version,
        "features": model.global_shap,
        "note": "V1-V28 are PCA-transformed variables; no fabricated financial meaning is assigned.",
    }
