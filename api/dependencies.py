"""Shared FastAPI dependencies."""

from __future__ import annotations

from api.db.session import get_db

__all__ = ["get_db"]
