"""Prediction request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    """A single transaction to score."""

    time: float = Field(..., alias="Time", ge=0)
    amount: float = Field(..., alias="Amount", ge=0)
    v1: float = Field(..., alias="V1")
    v2: float = Field(..., alias="V2")
    v3: float = Field(..., alias="V3")
    v4: float = Field(..., alias="V4")
    v5: float = Field(..., alias="V5")
    v6: float = Field(..., alias="V6")
    v7: float = Field(..., alias="V7")
    v8: float = Field(..., alias="V8")
    v9: float = Field(..., alias="V9")
    v10: float = Field(..., alias="V10")
    v11: float = Field(..., alias="V11")
    v12: float = Field(..., alias="V12")
    v13: float = Field(..., alias="V13")
    v14: float = Field(..., alias="V14")
    v15: float = Field(..., alias="V15")
    v16: float = Field(..., alias="V16")
    v17: float = Field(..., alias="V17")
    v18: float = Field(..., alias="V18")
    v19: float = Field(..., alias="V19")
    v20: float = Field(..., alias="V20")
    v21: float = Field(..., alias="V21")
    v22: float = Field(..., alias="V22")
    v23: float = Field(..., alias="V23")
    v24: float = Field(..., alias="V24")
    v25: float = Field(..., alias="V25")
    v26: float = Field(..., alias="V26")
    v27: float = Field(..., alias="V27")
    v28: float = Field(..., alias="V28")

    model_config = {"populate_by_name": True}

    def to_record(self) -> dict[str, Any]:
        """Convert to the raw column mapping expected by the ML pipeline."""
        record: dict[str, Any] = {"Time": self.time, "Amount": self.amount}
        for i in range(1, 29):
            record[f"V{i}"] = getattr(self, f"v{i}")
        return record


class PredictionResponse(BaseModel):
    """Response for a single prediction."""

    prediction_id: str
    fraud_probability: float
    predicted_class: str
    threshold: float
    model_version: str
    timestamp: str
    shap_contributions: list[dict[str, Any]] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Response for a batch prediction."""

    total: int
    fraud_count: int
    legitimate_count: int
    predictions: list[PredictionResponse]
    processing_time_ms: float
    download_csv: str | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_version: str | None = None
    database: str
    timestamp: datetime
    startup_issues: list[str] = Field(default_factory=list)
