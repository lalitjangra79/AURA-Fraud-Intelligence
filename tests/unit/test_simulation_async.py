"""Regression tests for the AURA live simulation pipeline.

These tests cover the real execution path: dataset loading, per-transaction
prediction, database persistence, alert creation, counter updates, WebSocket
broadcasting and error surfacing.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.db.base import Base
from api.db.models import FraudAlert, Transaction
from api.services import simulation as sim

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_phase8.db")


def _make_frame(rows: int = 5) -> pd.DataFrame:
    records = []
    for i in range(rows):
        record = {"Time": 100.0 + i, "Amount": 10.0 + i}
        for j in range(1, 29):
            record[f"V{j}"] = 0.0
        records.append(record)
    return pd.DataFrame(records)


class _FakeModel:
    """Deterministic stand-in for the frozen model bundle."""

    is_loaded = True
    load_error: str | None = None

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for record in records:
            is_fraud = float(record["Amount"]) >= 12.0
            results.append(
                {
                    "prediction_id": str(uuid.uuid4()),
                    "fraud_probability": 0.95 if is_fraud else 0.01,
                    "predicted_class": "FRAUD" if is_fraud else "LEGITIMATE",
                    "threshold": 0.449,
                    "model_version": "test",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "shap_contributions": [],
                }
            )
        return results


class _UnloadedModel(_FakeModel):
    is_loaded = False
    load_error = "bundle missing"

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        raise AssertionError("predict_records must not be called without a loaded model")


class _RecordingSubscriber:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def send_json(self, message: dict[str, Any]) -> None:
        self.messages.append(message)


@pytest.fixture(autouse=True)
def reset_simulation_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    engine = create_engine(f"sqlite:///{tmp_path / 'simulation.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    sim._state = sim.SimulationState()
    sim._dataset = _make_frame()
    monkeypatch.setattr(sim, "get_session_factory", lambda: factory)
    monkeypatch.setattr(sim, "get_model_service", lambda: _FakeModel())
    yield factory
    task = sim._state.task
    if task is not None and not task.done():
        task.cancel()
    sim._state = sim.SimulationState()
    sim._dataset = None
    engine.dispose()


async def _wait_for_task() -> None:
    while sim._state.task is not None and not sim._state.task.done():
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)


def _count(factory: Any, model: Any) -> int:
    session = factory()
    try:
        return session.query(model).count()
    finally:
        session.close()


def test_start_simulation_successfully() -> None:
    async def _runner() -> None:
        result = await sim.start(speed=1000.0)
        assert result["status"] == "running"
        assert result["processed"] == 0
        await _wait_for_task()
        assert sim.status()["status"] == "stopped"
        assert sim.status()["processed"] == 5

    asyncio.run(_runner())


def test_start_simulation_twice_does_not_duplicate() -> None:
    async def _runner() -> None:
        first = await sim.start(speed=1000.0)
        await asyncio.sleep(0)
        second = await sim.start(speed=1000.0)
        assert first["status"] == "running"
        assert second["status"] == "running"
        await _wait_for_task()
        assert sim.status()["processed"] == 5

    asyncio.run(_runner())


def test_stop_simulation() -> None:
    async def _runner() -> None:
        await sim.start(speed=1.0)
        await asyncio.sleep(0.05)
        result = await sim.stop()
        assert result["status"] == "stopped"
        assert sim.status()["status"] == "stopped"

    asyncio.run(_runner())


def test_restart_after_stopping() -> None:
    async def _runner() -> None:
        await sim.start(speed=1000.0)
        await _wait_for_task()
        await sim.stop()
        await sim.start(speed=1000.0)
        await _wait_for_task()
        await sim.stop()
        assert sim.status()["status"] == "stopped"
        assert sim.status()["processed"] == 5

    asyncio.run(_runner())


def test_dataset_loader_reads_non_empty_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    csv_path = tmp_path / "creditcard.csv"
    _make_frame(3).to_csv(csv_path, index=False)
    monkeypatch.setattr(
        sim,
        "get_settings",
        lambda: SimpleNamespace(dataset_path=csv_path, data_raw_dir=tmp_path),
    )
    sim._dataset = None
    sim._state = sim.SimulationState()

    frame = sim._load_dataset()

    assert frame is not None
    assert len(frame) == 3
    assert {"Time", "Amount", "V28"} <= set(frame.columns)
    assert sim.status()["last_error"] is None


def test_transactions_are_processed_and_persisted(
    reset_simulation_state: Any,
) -> None:
    factory = reset_simulation_state

    async def _runner() -> None:
        await sim.start(speed=1000.0)
        await _wait_for_task()

    asyncio.run(_runner())

    state = sim.status()
    assert state["processed"] == 5
    assert state["source_rows"] == 5
    # Amounts 12, 13 and 14 are fraudulent for the fake model -> 3 alerts.
    assert state["alerts"] == 3
    assert _count(factory, Transaction) == 5
    assert _count(factory, FraudAlert) == 3

    session = factory()
    try:
        alert = session.query(FraudAlert).first()
        assert alert is not None
        assert alert.severity == "high"
        assert alert.status == "Open"
        assert alert.fraud_probability == pytest.approx(0.95)
    finally:
        session.close()


def test_task_stays_active_until_stopped() -> None:
    async def _runner() -> None:
        await sim.start(speed=0.5)
        await asyncio.sleep(0.05)
        assert sim.status()["status"] == "running"
        assert sim._state.task is not None and not sim._state.task.done()
        await sim.stop()
        assert sim.status()["status"] == "stopped"

    asyncio.run(_runner())


def test_missing_dataset_is_reported_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sim,
        "get_settings",
        lambda: SimpleNamespace(
            dataset_path=tmp_path / "missing.csv", data_raw_dir=tmp_path / "raw"
        ),
    )
    sim._dataset = None
    subscriber = _RecordingSubscriber()
    sim.subscribe(subscriber)

    async def _runner() -> None:
        await sim.start(speed=1000.0)
        await _wait_for_task()

    asyncio.run(_runner())

    state = sim.status()
    assert state["status"] == "stopped"
    assert state["processed"] == 0
    assert state["last_error"] is not None
    assert "dataset not available" in state["last_error"]
    assert any(message.get("type") == "error" for message in subscriber.messages)
    sim.unsubscribe(subscriber)


def test_unloaded_model_is_surfaced_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sim, "get_model_service", lambda: _UnloadedModel())
    subscriber = _RecordingSubscriber()
    sim.subscribe(subscriber)

    async def _runner() -> None:
        await sim.start(speed=1000.0)
        await _wait_for_task()

    asyncio.run(_runner())

    state = sim.status()
    assert state["status"] == "stopped"
    assert state["processed"] == 0
    assert state["last_error"] is not None
    assert "model bundle unavailable" in state["last_error"]
    assert any(message.get("type") == "error" for message in subscriber.messages)
    sim.unsubscribe(subscriber)


def test_persistence_failure_is_surfaced(monkeypatch: pytest.MonkeyPatch) -> None:
    def _broken_factory() -> Any:
        raise RuntimeError("database offline")

    monkeypatch.setattr(sim, "get_session_factory", lambda: _broken_factory)
    subscriber = _RecordingSubscriber()
    sim.subscribe(subscriber)

    async def _runner() -> None:
        await sim.start(speed=1000.0)
        await _wait_for_task()

    asyncio.run(_runner())

    state = sim.status()
    assert state["status"] == "stopped"
    # Processing continues in memory, but the failure is reported, not swallowed.
    assert state["processed"] == 5
    assert state["last_error"] is not None
    assert "database persistence failed" in state["last_error"]
    errors = [message for message in subscriber.messages if message.get("type") == "error"]
    assert len(errors) == 1
    sim.unsubscribe(subscriber)


def test_transaction_processing_and_websocket() -> None:
    from api.main import app

    with TestClient(app) as client:
        messages: list[dict] = []
        with client.websocket_connect("/ws/simulation") as websocket:
            response = client.post("/api/simulation/start?speed=1000")
            assert response.status_code == 200
            assert response.json()["status"] == "running"
            for _ in range(6):
                messages.append(websocket.receive_json())
        types = [message.get("type") for message in messages]
        assert "transaction" in types
        assert "stopped" in types
        transaction = next(m for m in messages if m.get("type") == "transaction")
        assert transaction["processed"] >= 1
        assert "prediction" in transaction
        assert transaction["alerts"] >= 0
