"""FastAPI application entry point for AURA."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.core.errors import ApiError
from api.core.settings import get_settings
from api.core.startup import record_issue, validate_assets
from api.db.base import Base
from api.db.session import get_engine
from api.routes.alerts import router as alerts_router
from api.routes.explainability import router as explainability_router
from api.routes.health import router as health_router
from api.routes.models import router as models_router
from api.routes.monitoring import router as monitoring_router
from api.routes.predictions import router as predictions_router
from api.routes.simulation import router as simulation_router
from api.routes.transactions import router as transactions_router
from api.services import simulation as simulation_service
from api.services.model_service import ModelService, get_model_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aura.api")

settings = get_settings()


def _seed_model_metadata(service: ModelService) -> None:
    """Insert the active model metadata row when it is absent."""
    from api.db import models
    from api.db.session import get_session_factory

    session = get_session_factory()()
    try:
        exists = (
            session.query(models.ModelMetadata)
            .filter_by(model_version=service.model_version)
            .first()
        )
        if exists:
            return
        session.add(
            models.ModelMetadata(
                model_version=service.model_version,
                algorithm="xgboost",
                threshold=service.threshold,
                active=True,
            )
        )
        session.commit()
    finally:
        session.close()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Prepare shared state on startup and release it on shutdown."""
    Base.metadata.create_all(bind=get_engine())
    asset_issues = validate_assets(settings)
    service = get_model_service()
    service.load()
    if service.is_loaded:
        _seed_model_metadata(service)
    elif not asset_issues:
        # The bundle is present but unloadable (corrupt or incompatible); make that visible.
        record_issue(f"model bundle could not be loaded: {service.load_error}")
    try:
        yield
    finally:
        await simulation_service.shutdown()


app = FastAPI(title="AURA Fraud Intelligence API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiError)
async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    """Return a consistent error envelope."""
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(transactions_router)
app.include_router(alerts_router)
app.include_router(explainability_router)
app.include_router(models_router)
app.include_router(monitoring_router)
app.include_router(simulation_router)
