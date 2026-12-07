"""Prediction routes."""

from __future__ import annotations

import csv
import io
import time
from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from api.core.errors import invalid_input, model_not_loaded
from api.db import models
from api.db.session import get_db
from api.schemas.predictions import (
    BatchPredictionResponse,
    PredictionResponse,
    TransactionInput,
)
from api.services.model_service import get_model_service

router = APIRouter(tags=["predictions"])
MAX_BATCH_ROWS = 1000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@router.post("/api/predict", response_model=PredictionResponse)
def predict(transaction: TransactionInput, db: Session = Depends(get_db)) -> PredictionResponse:
    """Score a single transaction."""
    model = get_model_service()
    if not model.is_loaded:
        raise model_not_loaded()
    record = transaction.to_record()
    results = model.predict_records([record])
    result = results[0]
    # Persist transaction and prediction.
    db_transaction = models.Transaction(
        transaction_ref=result["prediction_id"],
        amount=transaction.amount,
        transaction_time=transaction.time,
        prediction_probability=result["fraud_probability"],
        predicted_class=result["predicted_class"],
        model_version=result["model_version"],
    )
    db.add(db_transaction)
    db.flush()
    if result["predicted_class"] == "FRAUD":
        db.add(
            models.FraudAlert(
                transaction_id=db_transaction.id,
                severity="high",
                status="Open",
                fraud_probability=result["fraud_probability"],
            )
        )
    db.commit()
    return PredictionResponse(**result)


@router.post("/api/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...), db: Session = Depends(get_db)
) -> BatchPredictionResponse:
    """Score transactions from an uploaded CSV file."""
    model = get_model_service()
    if not model.is_loaded:
        raise model_not_loaded()
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise invalid_input("uploaded file is too large")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise invalid_input("uploaded file must be UTF-8 CSV") from exc
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise invalid_input("CSV file is empty or missing a header")
    required = {"Time", "Amount"} | {f"V{i}" for i in range(1, 29)}
    missing = required - set(reader.fieldnames)
    if missing:
        raise invalid_input("CSV is missing required columns", sorted(missing))
    rows = list(reader)
    if not rows:
        raise invalid_input("CSV contains no data rows")
    if len(rows) > MAX_BATCH_ROWS:
        raise invalid_input(f"CSV exceeds maximum of {MAX_BATCH_ROWS} rows")
    records: list[dict[str, Any]] = []
    for row in rows:
        try:
            record = {
                "Time": float(row["Time"]),
                "Amount": float(row["Amount"]),
            }
            for i in range(1, 29):
                record[f"V{i}"] = float(row[f"V{i}"])
            records.append(record)
        except (TypeError, ValueError) as exc:
            raise invalid_input("CSV contains non-numeric or missing values", str(exc)) from exc

    started = time.perf_counter()
    results = model.predict_records(records)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    predictions = [PredictionResponse(**result) for result in results]
    fraud_count = sum(1 for item in predictions if item.predicted_class == "FRAUD")
    legitimate_count = len(predictions) - fraud_count

    for record, result in zip(records, results, strict=True):
        db_transaction = models.Transaction(
            transaction_ref=result["prediction_id"],
            amount=record["Amount"],
            transaction_time=record["Time"],
            prediction_probability=result["fraud_probability"],
            predicted_class=result["predicted_class"],
            model_version=result["model_version"],
        )
        db.add(db_transaction)
        db.flush()
        if result["predicted_class"] == "FRAUD":
            db.add(
                models.FraudAlert(
                    transaction_id=db_transaction.id,
                    severity="high",
                    status="Open",
                    fraud_probability=result["fraud_probability"],
                )
            )
    db.commit()

    # Build a CSV download payload as a data URI-friendly string.
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "prediction_id",
            "fraud_probability",
            "predicted_class",
            "threshold",
            "model_version",
            "timestamp",
        ]
    )
    for result in results:
        writer.writerow(
            [
                result["prediction_id"],
                result["fraud_probability"],
                result["predicted_class"],
                result["threshold"],
                result["model_version"],
                result["timestamp"],
            ]
        )
    download_csv = output.getvalue()

    return BatchPredictionResponse(
        total=len(predictions),
        fraud_count=fraud_count,
        legitimate_count=legitimate_count,
        predictions=predictions,
        processing_time_ms=elapsed_ms,
        download_csv=download_csv,
    )
