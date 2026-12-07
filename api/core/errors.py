"""Shared API error types and response envelopes."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, status


class ApiError(HTTPException):
    """HTTP error with a stable machine-readable code."""

    def __init__(self, status_code: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(
            status_code=status_code, detail={"code": code, "message": message, "details": details}
        )


def model_not_loaded() -> ApiError:
    """Return the standard error when no verified model bundle is available."""
    return ApiError(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "model_not_loaded",
        "No verified model bundle is loaded.",
    )


def invalid_input(message: str, details: Any = None) -> ApiError:
    """Return a 422 error for invalid request data."""
    return ApiError(status.HTTP_422_UNPROCESSABLE_ENTITY, "invalid_input", message, details)


def not_found(resource: str) -> ApiError:
    """Return a 404 error for a missing resource."""
    return ApiError(status.HTTP_404_NOT_FOUND, "not_found", f"{resource} was not found.")
