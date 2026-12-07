"""Health check route."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.core.startup import startup_issues
from api.db.session import get_db
from api.schemas.predictions import HealthResponse
from api.services.model_service import get_model_service

router = APIRouter(tags=["health"])


@router.get("/api/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    """Return service health, model status and database connectivity."""
    model = get_model_service()
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "error"
    overall = "ok" if model.is_loaded and db_status == "ok" else "degraded"
    return HealthResponse(
        status=overall,
        model_loaded=model.is_loaded,
        model_version=model.model_version if model.is_loaded else None,
        database=db_status,
        timestamp=datetime.now(UTC),
        startup_issues=startup_issues(),
    )
