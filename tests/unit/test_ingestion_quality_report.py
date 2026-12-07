"""Tests for the data quality report builder and writers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.conftest import write_transactions_csv

from src.ingestion.manifest import build_manifest
from src.ingestion.quality_report import (
    build_quality_report,
    render_markdown,
    write_quality_reports,
)
from src.ingestion.validator import ValidationConfig, validate_transactions

GENERATED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _report(transactions: pd.DataFrame, tmp_path: Path) -> dict[str, object]:
    csv_path = write_transactions_csv(transactions, tmp_path / "creditcard.csv")
    manifest = build_manifest(transactions, csv_path, generated_at=GENERATED_AT)
    validation = validate_transactions(transactions)
    return build_quality_report(transactions, validation, manifest, generated_at=GENERATED_AT)


@pytest.mark.unit
def test_report_captures_real_measured_values(transactions: pd.DataFrame, tmp_path: Path) -> None:
    report = _report(transactions, tmp_path)

    assert report["dataset"]["rows"] == 10  # type: ignore[index]
    assert report["dataset"]["sha256"]  # type: ignore[index]
    assert report["validation"]["is_valid"] is True  # type: ignore[index]
    assert report["class_distribution"]["fraud"] == 2  # type: ignore[index]
    assert report["class_distribution"]["fraud_percentage"] == pytest.approx(20.0)  # type: ignore[index]
    assert report["duplicates"]["duplicate_rows"] == 0  # type: ignore[index]
    assert report["amount_statistics"]["max"] == 19.0  # type: ignore[index]
    assert report["time_statistics"]["span_hours"] == pytest.approx(0.15)  # type: ignore[index]
    assert len(report["column_profile"]) == 31  # type: ignore[arg-type]
    assert [entry["column"] for entry in report["column_profile"]] == list(transactions.columns)  # type: ignore[index]


@pytest.mark.unit
def test_report_records_blocking_findings_and_markdown_verdict(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    frame = transactions.copy()
    frame.loc[0, "Class"] = 5
    frame.loc[1, "Amount"] = -1.0

    csv_path = write_transactions_csv(frame, tmp_path / "creditcard.csv")
    manifest = build_manifest(frame, csv_path, generated_at=GENERATED_AT)
    validation = validate_transactions(frame)
    assert not validation.is_valid

    report = build_quality_report(frame, validation, manifest, generated_at=GENERATED_AT)
    markdown = render_markdown(report)

    assert report["validation"]["is_valid"] is False  # type: ignore[index]
    assert "FAIL — blocking findings" in markdown
    assert "`invalid_label_values`" in markdown
    assert "`negative_amounts`" in markdown
    assert "report_version" not in markdown


@pytest.mark.unit
def test_report_is_valid_json_and_writers_create_files(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    report = _report(transactions, tmp_path)
    json_path = tmp_path / "docs" / "reports" / "data_quality_report.json"
    md_path = tmp_path / "docs" / "reports" / "data_quality_report.md"

    written_json, written_md = write_quality_reports(
        report, json_path=json_path, markdown_path=md_path
    )

    assert written_json == json_path
    assert written_md == md_path
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload == report
    text = md_path.read_text(encoding="utf-8")
    assert text.startswith("# AURA — Data Quality Report")
    assert "| 1 — fraud |" not in text.split("## Class distribution")[0]


@pytest.mark.unit
def test_duplicate_policy_is_stated_and_nothing_is_dropped(
    transactions: pd.DataFrame, tmp_path: Path
) -> None:
    frame = pd.concat([transactions, transactions.iloc[[0]]], ignore_index=True)
    csv_path = write_transactions_csv(frame, tmp_path / "creditcard.csv")
    manifest = build_manifest(frame, csv_path, generated_at=GENERATED_AT)
    validation = validate_transactions(frame, ValidationConfig(fail_on_duplicates=True))

    report = build_quality_report(frame, validation, manifest, generated_at=GENERATED_AT)
    markdown = render_markdown(report)

    assert report["duplicates"]["duplicate_rows"] == 1  # type: ignore[index]
    assert "preserved" in report["duplicates"]["policy"]  # type: ignore[index]
    assert "## Duplicates and missing values" in markdown
    assert len(frame) == 11
