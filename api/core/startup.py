"""Startup asset validation for the AURA API.

The frozen model bundle and the raw transaction dataset live under git-ignored paths
(``artifacts/`` and ``data/raw/``), so a fresh clone or a CI run has neither. Missing
assets must be reported clearly instead of surfacing as an opaque crash, so startup
records concrete issues that ``/api/health`` exposes.
"""

from __future__ import annotations

import logging
from pathlib import Path

from api.core.settings import Settings

logger = logging.getLogger(__name__)

_REQUIRED_BUNDLE_FILES: tuple[str, ...] = ("model.joblib", "metadata.json")

_issues: list[str] = []


def record_issue(message: str) -> None:
    """Record a startup problem once so health checks can report it."""
    if message not in _issues:
        _issues.append(message)
        logger.error("startup.asset.invalid: %s", message)


def startup_issues() -> list[str]:
    """Return a copy of the startup problems recorded so far."""
    return list(_issues)


def validate_assets(settings: Settings) -> list[str]:
    """Check that the model bundle and dataset exist on disk.

    Returns the list of problems found. Each problem is also recorded so the health
    endpoint can surface it without the process failing to start.
    """
    missing: list[str] = []
    bundle_dir = Path(settings.bundle_dir)
    for name in _REQUIRED_BUNDLE_FILES:
        candidate = bundle_dir / name
        if not candidate.is_file():
            missing.append(f"model bundle file missing: {candidate}")
    dataset = Path(settings.dataset_path)
    if not dataset.is_file():
        missing.append(f"dataset missing: {dataset}")
    for message in missing:
        record_issue(message)
    if not missing:
        logger.info("startup.assets.ok: bundle=%s dataset=%s", bundle_dir, dataset)
    return missing
