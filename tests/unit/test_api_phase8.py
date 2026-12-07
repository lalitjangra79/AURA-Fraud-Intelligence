"""Unit tests for Phase 8 API basics."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_phase8.db")

from api.main import app


@pytest.mark.unit
def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"ok", "degraded"}
    assert "model_loaded" in payload


@pytest.mark.unit
def test_alert_status_update_rejects_invalid_value() -> None:
    """An invalid alert status must be a 422, never a server error."""
    from api.db import models
    from api.db.session import get_session_factory

    session = get_session_factory()()
    try:
        transaction = models.Transaction(
            transaction_ref="audit-alert-status",
            amount=1.0,
            transaction_time=1.0,
            prediction_probability=0.9,
            predicted_class="FRAUD",
            model_version="audit",
        )
        session.add(transaction)
        session.flush()
        alert = models.FraudAlert(
            transaction_id=transaction.id,
            severity="high",
            status="Open",
            fraud_probability=0.9,
        )
        session.add(alert)
        session.commit()
        alert_id = alert.id
    finally:
        session.close()

    try:
        with TestClient(app) as client:
            invalid = client.patch(f"/api/alerts/{alert_id}", json={"status": "Bogus"})
            missing = client.patch(f"/api/alerts/{alert_id}", json={})
            assert invalid.status_code == 422
            assert invalid.json()["error"]["code"] == "invalid_input"
            assert missing.status_code == 422

            updated = client.patch(f"/api/alerts/{alert_id}", json={"status": "Resolved"})
            assert updated.status_code == 200
            assert updated.json()["status"] == "Resolved"
    finally:
        session = get_session_factory()()
        try:
            session.query(models.FraudAlert).filter_by(transaction_id=alert_id).delete()
            session.query(models.Transaction).filter_by(
                transaction_ref="audit-alert-status"
            ).delete()
            session.commit()
        finally:
            session.close()


@pytest.mark.unit
def test_prediction_endpoint() -> None:
    with TestClient(app) as client:
        payload = {"Time": 0.0, "Amount": 10.0}
        for i in range(1, 29):
            payload[f"V{i}"] = 0.0
        response = client.post("/api/predict", json=payload)
    # Model may be unavailable in CI; accept service-unavailable or success.
    assert response.status_code in {200, 503}
    if response.status_code == 200:
        body = response.json()
        assert body["predicted_class"] in {"FRAUD", "LEGITIMATE"}
        assert 0.0 <= body["fraud_probability"] <= 1.0
