"""Transaction history routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from api.core.errors import not_found
from api.db import models
from api.db.session import get_db

router = APIRouter(tags=["transactions"])


@router.get("/api/transactions")
def list_transactions(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    predicted_class: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """List transactions with pagination and optional filtering."""
    query = db.query(models.Transaction)
    if predicted_class is not None:
        query = query.filter(models.Transaction.predicted_class == predicted_class)
    total = query.count()
    items = (
        query.order_by(models.Transaction.created_at.desc())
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
                "transaction_ref": item.transaction_ref,
                "amount": item.amount,
                "transaction_time": item.transaction_time,
                "prediction_probability": item.prediction_probability,
                "predicted_class": item.predicted_class,
                "model_version": item.model_version,
                "created_at": item.created_at.isoformat(),
            }
            for item in items
        ],
    }


@router.get("/api/transactions/{transaction_id}")
def get_transaction(transaction_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return one transaction."""
    item = db.get(models.Transaction, transaction_id)
    if item is None:
        raise not_found("Transaction")
    return {
        "id": item.id,
        "transaction_ref": item.transaction_ref,
        "amount": item.amount,
        "transaction_time": item.transaction_time,
        "prediction_probability": item.prediction_probability,
        "predicted_class": item.predicted_class,
        "model_version": item.model_version,
        "created_at": item.created_at.isoformat(),
    }
