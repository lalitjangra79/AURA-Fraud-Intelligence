"""Simulation routes."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.services.simulation import start, status, stop, subscribe, unsubscribe

router = APIRouter(tags=["simulation"])


@router.post("/api/simulation/start")
async def simulation_start(speed: float = 1.0) -> dict:
    """Start the transaction simulation."""
    return await start(speed)


@router.post("/api/simulation/stop")
async def simulation_stop() -> dict:
    """Stop the transaction simulation."""
    return await stop()


@router.get("/api/simulation/status")
def simulation_status() -> dict:
    """Return simulation status."""
    return status()


@router.websocket("/ws/simulation")
async def simulation_websocket(websocket: WebSocket) -> None:
    """Stream simulation events to clients."""
    await websocket.accept()
    subscribe(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        unsubscribe(websocket)
    finally:
        unsubscribe(websocket)
