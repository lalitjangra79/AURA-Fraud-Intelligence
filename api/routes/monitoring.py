"""Monitoring routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.db import models
from api.db.session import get_db

router = APIRouter(tags=["monitoring"])


@router.get("/api/monitoring/drift")
def drift() -> dict:
    """Return the latest drift status (no fabricated metrics)."""
    return {
        "status": "not_available",
        "message": "Live drift reporting requires a stored reference window and current window; none is available yet.",
        "drifted_features": [],
    }


@router.get("/api/monitoring/health")
def monitoring_health(db: Session = Depends(get_db)) -> dict:
    """Return basic prediction distribution metrics from stored transactions."""
    total = db.query(func.count(models.Transaction.id)).scalar() or 0
    fraud = (
        db.query(func.count(models.Transaction.id))
        .filter(models.Transaction.predicted_class == "FRAUD")
        .scalar()
        or 0
    )
    rate = (fraud / total) if total else 0.0
    return {
        "total_transactions": int(total),
        "fraud_predictions": int(fraud),
        "fraud_prediction_rate": rate,
        "live_accuracy_available": False,
        "note": "Ground-truth labels are not available for live transactions, so accuracy and recall cannot be calculated.",
    }
