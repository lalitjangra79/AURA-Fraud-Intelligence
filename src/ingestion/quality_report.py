"""Human- and machine-readable data quality reports.

The report combines three already-computed facts: the raw frame (profiled here), the
validation result and the dataset manifest. It contains only measured values — no thresholds
are invented and nothing is estimated.

Two artefacts are produced:

* JSON for tooling and later phases (drift baselines, CI assertions);
* Markdown for reviewers, stating the verdict and every finding explicitly.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.ingestion.manifest import DatasetManifest
from src.ingestion.schema import (
    AMOUNT_COLUMN,
    DATASET_NAME,
    EXPECTED_COLUMNS,
    LABEL_COLUMN,
    TIME_COLUMN,
    schema_contract,
)
from src.ingestion.validator import ValidationResult

logger = logging.getLogger(__name__)

REPORT_VERSION: Final[str] = "1"


def _finite(series: pd.Series) -> pd.Series:
    """Return a float copy with ±inf replaced by NaN, so JSON output stays valid."""
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _numeric_summary(series: pd.Series) -> dict[str, float | int | None]:
    """Describe one numeric series with count, missing, min, max, mean and median."""
    finite = _finite(series)
    observed = finite.dropna()
    if observed.empty:
        return {
            "count": 0,
            "missing": int(len(finite) - len(observed)),
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
        }
    return {
        "count": int(len(observed)),
        "missing": int(len(finite) - len(observed)),
        "min": float(observed.min()),
        "max": float(observed.max()),
        "mean": float(observed.mean()),
        "median": float(observed.median()),
    }


def _column_profile(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Profile every column: dtype, missing count, distinct values and numeric summary."""
    profile: list[dict[str, Any]] = []
    for column in frame.columns:
        name = str(column)
        series = frame[column]
        entry: dict[str, Any] = {
            "column": name,
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "distinct": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            entry["numeric"] = _numeric_summary(series)
        profile.append(entry)
    return profile


def _class_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    """Return observed label counts; empty when the label column is absent."""
    if LABEL_COLUMN not in frame.columns:
        return {"column": LABEL_COLUMN, "available": False}
    labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    fraud = int((labels == 1).sum())
    legitimate = int((labels == 0).sum())
    known = fraud + legitimate
    return {
        "column": LABEL_COLUMN,
        "available": True,
        "fraud": fraud,
        "legitimate": legitimate,
        "unknown": int(labels.isna().sum()),
        "fraud_percentage": (fraud / known * 100.0) if known else 0.0,
    }


def build_quality_report(
    frame: pd.DataFrame,
    validation: ValidationResult,
    manifest: DatasetManifest,
    *,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build the data quality report payload.

    Args:
        frame: Raw transactions the checks ran against.
        validation: Result of :func:`src.ingestion.validator.validate_transactions`.
        manifest: Manifest for the same frame and file.
        generated_at: Timestamp override for tests; defaults to the current UTC time.

    Returns:
        A JSON-serialisable dictionary.
    """
    timestamp = generated_at or datetime.now(UTC)

    amount_statistics: dict[str, Any] = {"column": AMOUNT_COLUMN, "available": False}
    if AMOUNT_COLUMN in frame.columns:
        amount_statistics = {
            "column": AMOUNT_COLUMN,
            "available": True,
            **_numeric_summary(frame[AMOUNT_COLUMN]),
            "zero_amount_rows": int((_finite(frame[AMOUNT_COLUMN]) == 0).sum()),
        }

    time_statistics: dict[str, Any] = {"column": TIME_COLUMN, "available": False}
    if TIME_COLUMN in frame.columns:
        time_statistics = {
            "column": TIME_COLUMN,
            "available": True,
            **_numeric_summary(frame[TIME_COLUMN]),
            "span_hours": manifest.time_span_hours,
        }

    missing_by_column = {
        str(column): int(count) for column, count in frame.isna().sum().items() if int(count)
    }

    return {
        "report_version": REPORT_VERSION,
        "generated_at_utc": timestamp.astimezone(UTC).isoformat(),
        "dataset": {
            "name": DATASET_NAME,
            "file_name": manifest.file_name,
            "sha256": manifest.sha256,
            "file_size_bytes": manifest.file_size_bytes,
            "rows": manifest.rows,
            "columns": manifest.columns,
            "schema_version": manifest.schema_version,
        },
        "contract": schema_contract(),
        "validation": validation.as_dict(),
        "missing_values": {
            "total": manifest.missing_value_total,
            "by_column": missing_by_column,
        },
        "duplicates": {
            "duplicate_rows": manifest.duplicate_rows,
            "rows_after_dropping_duplicates": int(manifest.rows - manifest.duplicate_rows),
            "policy": "reported and preserved; raw data is never modified",
        },
        "class_distribution": _class_distribution(frame),
        "amount_statistics": amount_statistics,
        "time_statistics": time_statistics,
        "column_profile": _column_profile(frame),
        "expected_columns": list(EXPECTED_COLUMNS),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a report payload as Markdown.

    Args:
        report: Payload from :func:`build_quality_report`.

    Returns:
        Markdown text ending with a newline.
    """
    dataset = report["dataset"]
    validation = report["validation"]
    classes = report["class_distribution"]
    amounts = report["amount_statistics"]
    times = report["time_statistics"]
    duplicates = report["duplicates"]

    verdict = (
        "PASS — no blocking findings" if validation["is_valid"] else "FAIL — blocking findings"
    )
    lines: list[str] = [
        "# AURA — Data Quality Report",
        "",
        f"*Generated at {report['generated_at_utc']} from `{dataset['file_name']}`.*",
        "",
        "Every value below is computed from the file named above; nothing is estimated.",
        "",
        "## Verdict",
        "",
        f"**{verdict}** — {validation['error_count']} error(s), "
        f"{validation['warning_count']} warning(s).",
        "",
        "## Dataset",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Dataset | {dataset['name']} |",
        f"| File | `{dataset['file_name']}` |",
        f"| SHA-256 | `{dataset['sha256']}` |",
        f"| File size | {dataset['file_size_bytes']:,} bytes |",
        f"| Rows | {dataset['rows']:,} |",
        f"| Columns | {dataset['columns']} |",
        f"| Schema version | {dataset['schema_version']} |",
        "",
        "## Findings",
        "",
    ]

    issues = validation["issues"]
    if issues:
        lines += [
            "| Severity | Code | Count | Columns | Message |",
            "| --- | --- | ---: | --- | --- |",
        ]
        for issue in issues:
            columns = ", ".join(issue["columns"]) if issue["columns"] else "—"
            lines.append(
                f"| {issue['severity']} | `{issue['code']}` | {issue['count']} | {columns} | "
                f"{issue['message']} |"
            )
    else:
        lines.append("No findings: the dataset matches the contract and every value check passed.")
    lines.append("")

    lines += [
        "## Class distribution",
        "",
    ]
    if classes.get("available"):
        lines += [
            "| Class | Rows | Share |",
            "| --- | ---: | ---: |",
            f"| 1 — fraud | {classes['fraud']:,} | {classes['fraud_percentage']:.3f}% |",
            f"| 0 — legitimate | {classes['legitimate']:,} | "
            f"{100.0 - classes['fraud_percentage']:.3f}% |",
        ]
        if classes["unknown"]:
            lines.append(f"| unknown | {classes['unknown']:,} | — |")
    else:
        lines.append("Label column not available in this file.")
    lines.append("")

    lines += [
        "## Amount and time",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    if amounts.get("available"):
        lines += [
            f"| Amount min | {amounts['min']} |",
            f"| Amount max | {amounts['max']} |",
            f"| Amount mean | {amounts['mean']} |",
            f"| Amount median | {amounts['median']} |",
            f"| Zero-amount rows | {amounts['zero_amount_rows']:,} |",
        ]
    else:
        lines.append("| Amount | column not available |")
    if times.get("available"):
        lines += [
            f"| Time min (s) | {times['min']} |",
            f"| Time max (s) | {times['max']} |",
            f"| Time span (hours) | {times['span_hours']} |",
        ]
    else:
        lines.append("| Time | column not available |")
    lines.append("")

    lines += [
        "## Duplicates and missing values",
        "",
        f"- Duplicate rows: **{duplicates['duplicate_rows']:,}** ({duplicates['policy']}).",
        f"- Missing cells: **{report['missing_values']['total']:,}**.",
        "",
    ]
    by_column = report["missing_values"]["by_column"]
    if by_column:
        lines += ["| Column | Missing |", "| --- | ---: |"]
        lines += [f"| {column} | {count:,} |" for column, count in by_column.items()]
        lines.append("")

    lines += [
        "## Columns",
        "",
        "| Column | dtype | Distinct | Missing |",
        "| --- | --- | ---: | ---: |",
    ]
    lines += [
        f"| {entry['column']} | `{entry['dtype']}` | {entry['distinct']:,} | {entry['missing']:,} |"
        for entry in report["column_profile"]
    ]
    lines.append("")
    return "\n".join(lines)


def write_quality_reports(
    report: dict[str, Any],
    *,
    json_path: Path,
    markdown_path: Path,
) -> tuple[Path, Path]:
    """Persist the report as JSON and Markdown, creating parent directories.

    Args:
        report: Payload from :func:`build_quality_report`.
        json_path: Destination for the machine-readable report.
        markdown_path: Destination for the human-readable report.

    Returns:
        ``(json_path, markdown_path)`` as written.
    """
    json_destination = Path(json_path)
    markdown_destination = Path(markdown_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    markdown_destination.parent.mkdir(parents=True, exist_ok=True)

    json_destination.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_destination.write_text(render_markdown(report), encoding="utf-8")

    logger.info("Wrote data quality report JSON to %s", json_destination.resolve())
    logger.info("Wrote data quality report Markdown to %s", markdown_destination.resolve())
    return json_destination, markdown_destination
