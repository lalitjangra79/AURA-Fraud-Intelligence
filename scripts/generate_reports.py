"""Generate the dataset manifest and data quality reports from the raw CSV.

This is a thin orchestrator over ``src.ingestion``: it loads the raw file, validates it,
builds the manifest, then writes all three artefacts. It performs no cleaning and modifies no
input file.

Outputs (defaults):
    data/processed/manifest.json
    docs/reports/data_quality_report.json
    docs/reports/data_quality_report.md

Exit codes:
    0 -- reports written and validation passed
    1 -- reports written but validation found blocking issues
    2 -- dataset missing or unreadable (no reports written)

Examples:
    python scripts/generate_reports.py
    python scripts/generate_reports.py --data data/raw/creditcard.csv --log-level DEBUG
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap for `python scripts/...`
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.loader import DatasetError, load_raw_transactions  # noqa: E402
from src.ingestion.manifest import build_manifest, write_manifest  # noqa: E402
from src.ingestion.quality_report import (  # noqa: E402
    build_quality_report,
    write_quality_reports,
)
from src.ingestion.schema import DATASET_CSV_NAME  # noqa: E402
from src.ingestion.validator import validate_transactions  # noqa: E402

logger = logging.getLogger("aura.generate_reports")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the raw dataset and write its manifest and quality reports.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            os.environ.get("CREDITCARD_DATA_FILE", f"data/raw/{DATASET_CSV_NAME}"),
        ),
        help="Raw CSV path (default: CREDITCARD_DATA_FILE or data/raw/creditcard.csv).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifest.json"),
        help="Manifest output path (default: data/processed/manifest.json).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("docs/reports/data_quality_report.json"),
        help="Quality report JSON output path.",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=Path("docs/reports/data_quality_report.md"),
        help="Quality report Markdown output path.",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the report pipeline and return a process exit code."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")

    try:
        frame = load_raw_transactions(args.data)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 2

    validation = validate_transactions(frame)
    manifest = build_manifest(frame, args.data, generated_at=datetime.now(UTC))
    report = build_quality_report(frame, validation, manifest, generated_at=datetime.now(UTC))

    write_manifest(manifest, args.manifest)
    json_path, markdown_path = write_quality_reports(
        report,
        json_path=args.report_json,
        markdown_path=args.report_md,
    )

    print(
        f"Rows: {manifest.rows:,} | Columns: {manifest.columns} | "
        f"Fraud: {manifest.fraud_count:,} ({manifest.fraud_percentage:.4f}%) | "
        f"Duplicates: {manifest.duplicate_rows:,}"
    )
    print(f"SHA-256: {manifest.sha256}")
    print(f"Manifest: {args.manifest}")
    print(f"Report:   {json_path}")
    print(f"Report:   {markdown_path}")

    if validation.is_valid:
        print(f"Validation: PASS ({len(validation.warnings)} warning(s))")
        return 0

    print(f"Validation: FAIL ({len(validation.errors)} error(s))", file=sys.stderr)
    for issue in validation.errors:
        print(f"  [{issue.code}] {issue.message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
