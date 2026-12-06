"""Unit tests for the scaffold verifier (``scripts/verify_structure.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.verify_structure import is_ignored, run_checks


@pytest.mark.unit
def test_is_ignored_matches_directory_prefix() -> None:
    patterns = ["data/raw/", "artifacts/"]
    assert is_ignored("data/raw/creditcard.csv", patterns)
    assert is_ignored("data/raw", patterns)
    assert is_ignored("artifacts/model.joblib", patterns)
    assert not is_ignored("src/ingestion/loader.py", patterns)


@pytest.mark.unit
def test_is_ignored_matches_bare_names_and_suffix_globs() -> None:
    patterns = [".env", "node_modules/", "*.csv"]
    assert is_ignored(".env", patterns)
    assert is_ignored("frontend/node_modules/pkg/index.js", patterns)
    assert is_ignored("data/raw/creditcard.csv", patterns)
    assert not is_ignored(".env.example", patterns)


@pytest.mark.unit
def test_run_checks_passes_for_this_repository() -> None:
    failures = [result for result in run_checks() if not result.ok]
    assert failures == [], f"scaffold regressions: {failures}"


@pytest.mark.unit
def test_run_checks_detects_a_missing_directory(tmp_path: Path) -> None:
    failures = [result for result in run_checks(tmp_path) if not result.ok]
    names = {result.name for result in failures}
    assert "directory:src/ingestion" in names
    assert "file:README.md" in names
