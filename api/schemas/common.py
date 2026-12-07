"""Common API schemas."""

from __future__ import annotations

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Standard error envelope."""

    code: str
    message: str
    details: object | None = None
