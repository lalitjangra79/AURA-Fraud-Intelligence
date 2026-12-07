"""Fraud alert routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from api.core.errors import invalid_input, not_found
from api.db import models
from api.db.session import get_db

router = APIRouter(tags=["alerts"])


@router.get("/api/alerts")
def list_alerts(
    status: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List fraud alerts."""
    query = db.query(models.FraudAlert)
    if status is not None:
        query = query.filter(models.FraudAlert.status == status)
    total = query.count()
    items = (
        query.order_by(models.FraudAlert.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            {
                "id": item.id,
                "transaction_id": item.transaction_id,
                "severity": item.severity,
                "status": item.status,
                "fraud_probability": item.fraud_probability,
                "created_at": item.created_at.isoformat(),
                "resolved_at": item.resolved_at.isoformat() if item.resolved_at else None,
            }
            for item in items
        ],
    }


@router.get("/api/alerts/{alert_id}")
def get_alert(alert_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return one alert."""
    item = db.get(models.FraudAlert, alert_id)
    if item is None:
        raise not_found("Alert")
    return {
        "id": item.id,
        "transaction_id": item.transaction_id,
        "severity": item.severity,
        "status": item.status,
        "fraud_probability": item.fraud_probability,
        "created_at": item.created_at.isoformat(),
        "resolved_at": item.resolved_at.isoformat() if item.resolved_at else None,
    }


@router.patch("/api/alerts/{alert_id}")
def update_alert(
    alert_id: int, payload: dict[str, Any], db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Update alert status."""
    item = db.get(models.FraudAlert, alert_id)
    if item is None:
        raise not_found("Alert")
    status_value = payload.get("status")
    if not isinstance(status_value, str) or status_value not in {
        "Open",
        "Investigating",
        "Resolved",
    }:
        raise invalid_input("status must be one of Open, Investigating, Resolved")
    item.status = status_value
    if status_value == "Resolved":
        from datetime import UTC, datetime

        item.resolved_at = datetime.now(UTC)
    db.commit()
    return {"id": item.id, "status": item.status}
