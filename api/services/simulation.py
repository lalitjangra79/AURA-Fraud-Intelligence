"""In-memory fraud simulation engine."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from api.core.settings import Settings, get_settings
from api.db import models
from api.db.session import get_session_factory
from api.services.model_service import get_model_service

logger = logging.getLogger(__name__)

RAW_INPUT_COLUMNS: tuple[str, ...] = (
    "Time",
    "Amount",
    *tuple(f"V{i}" for i in range(1, 29)),
)
SAMPLE_SEED = 42


@dataclass
class SimulationState:
    """Mutable state for a simulation session."""

    status: str = "stopped"
    speed: float = 1.0
    processed: int = 0
    alerts: int = 0
    source_rows: int = 0
    last_error: str | None = None
    task: asyncio.Task[None] | None = None
    subscribers: list[Any] = field(default_factory=list)


_state = SimulationState()
_dataset: pd.DataFrame | None = None


def _dataset_path(settings: Settings) -> Path:
    """Return the single dataset path the simulation is configured to use."""
    return Path(settings.dataset_path).expanduser()


def _load_dataset() -> pd.DataFrame | None:
    """Load (and cache) the credit-card dataset used for simulation."""
    global _dataset
    if _dataset is not None:
        return _dataset

    settings = get_settings()
    path = _dataset_path(settings)
    cwd = Path.cwd()
    exists = path.is_file()
    logger.info("simulation.dataset.check path=%s cwd=%s exists=%s", path, cwd, exists)
    if not exists:
        message = (
            f"dataset not available at {path} (cwd={cwd}); "
            "set CREDITCARD_DATA_FILE or place the CSV at that path"
        )
        logger.error("simulation.dataset.unavailable %s", message)
        _state.last_error = message
        return None
    try:
        frame = pd.read_csv(path, usecols=list(RAW_INPUT_COLUMNS))
    except Exception as exc:  # noqa: BLE001
        logger.exception("simulation.dataset.load_failed path=%s error=%s", path, exc)
        _state.last_error = f"failed to load dataset {path}: {exc}"
        return None
    if frame.empty:
        logger.error("simulation.dataset.empty path=%s", path)
        _state.last_error = f"dataset {path} contains no rows"
        return None
    _dataset = frame
    _state.last_error = None
    logger.info(
        "simulation.dataset.loaded path=%s size_bytes=%d rows=%d columns=%d",
        path,
        path.stat().st_size,
        len(frame),
        frame.shape[1],
    )
    return _dataset


def _record_from_row(row: pd.Series) -> dict[str, float]:
    """Build a raw 30-feature transaction record from a dataset row."""
    record: dict[str, float] = {"Time": float(row["Time"]), "Amount": float(row["Amount"])}
    for i in range(1, 29):
        record[f"V{i}"] = float(row[f"V{i}"])
    return record


def _persist_prediction(record: dict[str, float], result: dict[str, Any]) -> bool:
    """Persist one simulated transaction and its alert; return whether an alert was written."""
    factory = get_session_factory()
    session: Session = factory()
    try:
        db_transaction = models.Transaction(
            transaction_ref=result["prediction_id"],
            amount=float(record["Amount"]),
            transaction_time=float(record["Time"]),
            prediction_probability=float(result["fraud_probability"]),
            predicted_class=result["predicted_class"],
            model_version=result["model_version"],
        )
        session.add(db_transaction)
        session.flush()
        alert_created = False
        if result["predicted_class"] == "FRAUD":
            session.add(
                models.FraudAlert(
                    transaction_id=db_transaction.id,
                    severity="high",
                    status="Open",
                    fraud_probability=float(result["fraud_probability"]),
                )
            )
            alert_created = True
        session.commit()
        logger.info(
            "simulation.db.persisted transaction_ref=%s predicted_class=%s alert_created=%s",
            result["prediction_id"],
            result["predicted_class"],
            alert_created,
        )
        return alert_created
    except Exception:
        session.rollback()
        logger.exception(
            "simulation.db.persist_failed transaction_ref=%s", result.get("prediction_id")
        )
        raise
    finally:
        session.close()


async def _broadcast(message: dict[str, Any]) -> None:
    for subscriber in list(_state.subscribers):
        try:
            await subscriber.send_json(message)
        except Exception as exc:  # noqa: BLE001
            logger.warning("simulation.websocket.broadcast_failed error=%r", exc)
            if subscriber in _state.subscribers:
                _state.subscribers.remove(subscriber)


async def _run() -> None:
    reason = "source_exhausted"
    try:
        frame = _load_dataset()
        if frame is None:
            _state.status = "stopped"
            reason = "dataset_unavailable"
            logger.error(
                "simulation.task.aborted reason=dataset_unavailable error=%s", _state.last_error
            )
            await _broadcast(
                {
                    "type": "error",
                    "message": _state.last_error or "dataset not available for simulation",
                }
            )
            return

        model = get_model_service()
        if not model.is_loaded:
            message = f"model bundle unavailable: {model.load_error}"
            _state.last_error = message
            _state.status = "stopped"
            reason = "model_unavailable"
            logger.error("simulation.task.aborted reason=model_unavailable error=%s", message)
            await _broadcast({"type": "error", "message": message})
            return

        rows = frame.sample(frac=1.0, random_state=SAMPLE_SEED).reset_index(drop=True)
        _state.source_rows = len(rows)
        logger.info("simulation.task.started source_rows=%d speed=%.2f", len(rows), _state.speed)

        index = 0
        while _state.status == "running" and index < len(rows):
            record = _record_from_row(rows.iloc[index])
            results = await asyncio.to_thread(model.predict_records, [record])
            result = results[0] if results else None

            if result is not None:
                try:
                    await asyncio.to_thread(_persist_prediction, record, result)
                except Exception as exc:  # noqa: BLE001
                    first_failure = _state.last_error is None
                    _state.last_error = f"database persistence failed: {exc}"
                    logger.exception("simulation.db.unavailable index=%d error=%s", index, exc)
                    if first_failure:
                        await _broadcast({"type": "error", "message": _state.last_error})

            _state.processed += 1
            is_fraud = result is not None and result["predicted_class"] == "FRAUD"
            if is_fraud:
                _state.alerts += 1
            logger.info(
                "simulation.transaction.processed index=%d processed=%d class=%s "
                "probability=%s alert=%s",
                index,
                _state.processed,
                result["predicted_class"] if result else "none",
                f"{result['fraud_probability']:.6f}" if result else "n/a",
                is_fraud,
            )
            await _broadcast(
                {
                    "type": "transaction",
                    "simulated": True,
                    "transaction": record,
                    "prediction": result,
                    "processed": _state.processed,
                    "alerts": _state.alerts,
                }
            )
            index += 1
            await asyncio.sleep(1.0 / max(_state.speed, 0.1))

        if _state.status == "running":
            reason = "source_exhausted"
        logger.info(
            "simulation.task.finished reason=%s processed=%d alerts=%d",
            reason,
            _state.processed,
            _state.alerts,
        )
        await _broadcast(
            {"type": "stopped", "processed": _state.processed, "alerts": _state.alerts}
        )
    except asyncio.CancelledError:
        logger.info(
            "simulation.task.cancelled processed=%d alerts=%d",
            _state.processed,
            _state.alerts,
        )
        await _broadcast(
            {"type": "stopped", "processed": _state.processed, "alerts": _state.alerts}
        )
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("simulation.task.failed error=%s", exc)
        _state.last_error = str(exc)
        await _broadcast({"type": "error", "message": str(exc)})
    finally:
        if _state.status == "running":
            _state.status = "stopped"
        _state.task = None


async def start(speed: float = 1.0) -> dict[str, Any]:
    """Start the simulation in the active event loop."""
    if _state.status == "running" and _state.task is not None and not _state.task.done():
        logger.info(
            "simulation.start.ignored reason=already_running processed=%d", _state.processed
        )
        return {
            "status": "running",
            "processed": _state.processed,
            "alerts": _state.alerts,
            "source_rows": _state.source_rows,
        }

    # Clean up any stale task before starting a new one.
    if _state.task is not None and not _state.task.done():
        _state.task.cancel()
        with contextlib.suppress(BaseException):
            await _state.task

    _state.status = "running"
    _state.speed = speed
    _state.processed = 0
    _state.alerts = 0
    _state.source_rows = 0
    _state.last_error = None
    _state.task = asyncio.create_task(_run())
    logger.info("simulation.start.requested speed=%.2f", speed)
    return {"status": "running", "processed": 0, "alerts": 0, "source_rows": 0}


async def stop() -> dict[str, Any]:
    """Stop the simulation and cancel its task safely."""
    logger.info("simulation.stop.requested processed=%d", _state.processed)
    _state.status = "stopped"
    task = _state.task
    if task is not None and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    _state.task = None
    return {
        "status": "stopped",
        "processed": _state.processed,
        "alerts": _state.alerts,
        "source_rows": _state.source_rows,
        "last_error": _state.last_error,
    }


def status() -> dict[str, Any]:
    """Return simulation status."""
    if _state.task is not None and _state.task.done() and _state.status == "running":
        _state.status = "stopped"
    return {
        "status": _state.status,
        "processed": _state.processed,
        "alerts": _state.alerts,
        "speed": _state.speed,
        "source_rows": _state.source_rows,
        "last_error": _state.last_error,
    }


def subscribe(websocket: Any) -> None:
    """Register a WebSocket subscriber."""
    _state.subscribers.append(websocket)
    logger.info("simulation.websocket.subscribed subscribers=%d", len(_state.subscribers))


def unsubscribe(websocket: Any) -> None:
    """Unregister a WebSocket subscriber."""
    if websocket in _state.subscribers:
        _state.subscribers.remove(websocket)
    logger.info("simulation.websocket.unsubscribed subscribers=%d", len(_state.subscribers))


async def shutdown() -> None:
    """Clean up any active simulation task during application shutdown."""
    await stop()
