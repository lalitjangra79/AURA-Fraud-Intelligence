"""Build the leakage-safe Phase 4 feature matrices.

Pipeline: load the raw CSV read-only -> validate it (Phase 2 rules) -> audit it for preprocessing
-> split chronologically -> fit ``log1p(Amount)`` scaling on the training window only -> transform
train/validation/test with that frozen state -> write the feature specification, the fitted
preprocessor and the partition summary.

Nothing is written to ``data/raw``. Outputs go to ``data/processed/phase4/`` (git-ignored) and
the partitioned feature files are gzip-compressed CSV, so no extra dependency is needed.

Exit codes:
    0 -- features built
    1 -- validation, configuration or preprocessing failure
    2 -- dataset missing or unreadable

Examples:
    python scripts/build_features.py
    python scripts/build_features.py --no-partitions
    python scripts/build_features.py --data data/raw/creditcard.csv --log-level DEBUG
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap for `python scripts/...`
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.features.build import FeatureBuildError, assert_no_forbidden_columns  # noqa: E402
from src.features.spec import (  # noqa: E402
    DEFAULT_FEATURE_CONFIG,
    FeatureSpec,
    FeatureSpecError,
    load_feature_spec,
)
from src.ingestion.loader import DatasetError, load_raw_transactions  # noqa: E402
from src.ingestion.schema import DATASET_CSV_NAME  # noqa: E402
from src.ingestion.validator import validate_transactions  # noqa: E402
from src.preprocessing.preprocessor import (  # noqa: E402
    FittedPreprocessor,
    PreprocessingError,
    fit_preprocessor,
)
from src.preprocessing.split import (  # noqa: E402
    DEFAULT_SPLIT_CONFIG,
    PARTITION_NAMES,
    SplitError,
    SplitResult,
    chronological_split,
    load_split_config,
)
from src.preprocessing.validation import (  # noqa: E402
    assert_preprocessing_ready,
    duplicate_span_report,
)

logger = logging.getLogger("aura.build_features")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build chronological, leakage-safe Phase 4 feature matrices.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("CREDITCARD_DATA_FILE", f"data/raw/{DATASET_CSV_NAME}")),
        help="Raw CSV path (default: CREDITCARD_DATA_FILE or data/raw/creditcard.csv).",
    )
    parser.add_argument(
        "--split-config",
        type=Path,
        default=DEFAULT_SPLIT_CONFIG,
        help=f"Split YAML (default: {DEFAULT_SPLIT_CONFIG}).",
    )
    parser.add_argument(
        "--feature-config",
        type=Path,
        default=DEFAULT_FEATURE_CONFIG,
        help=f"Feature-spec YAML (default: {DEFAULT_FEATURE_CONFIG}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/phase4"),
        help="Directory for the feature spec, preprocessor and partitions.",
    )
    parser.add_argument(
        "--no-partitions",
        action="store_true",
        help="Write metadata only; skip the gzip-compressed feature CSVs.",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def _export_partition(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    spec: FeatureSpec,
    path: Path,
) -> Path:
    """Write ``row_id``, features, target and the ordering column to a gzip CSV."""
    assert_no_forbidden_columns(features)
    export = features.copy()
    export.insert(0, "row_id", frame.index.to_numpy())
    export[spec.target] = frame[spec.target].to_numpy()
    export[spec.time_column] = frame[spec.time_column].to_numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(path, index=False, compression="gzip")
    return path


def _print_report(
    result: SplitResult,
    preprocessor: FittedPreprocessor,
    duplicates: dict[str, Any],
    spec: FeatureSpec,
) -> None:
    print("AURA — Phase 4 feature build (chronological, train-fitted)")
    print("=" * 78)
    print(
        f"Requested fractions: {result.fractions.as_dict()} "
        f"(boundaries snap forward to the next timestamp group)"
    )
    print(f"Features            : {len(spec.feature_names)} ({', '.join(spec.feature_names)})")
    print(
        f"Amount scaler       : mean={preprocessor.amount_scaler.mean:.6f}, "
        f"std={preprocessor.amount_scaler.std:.6f}, "
        f"fitted on {preprocessor.amount_scaler.observations:,} training rows"
    )
    print(f"Fitted boundary     : max(train Time) = {preprocessor.fitted_time_max:,.0f} s")
    print()
    header = f"{'partition':<12}{'rows':>9}{'fraud':>8}{'fraud %':>10}{'time min':>12}{'time max':>12}{'span h':>9}{'row ids':>18}"
    print(header)
    print("-" * len(header))
    for summary in result.summaries():
        print(
            f"{summary.name:<12}{summary.rows:>9,}{summary.fraud_rows:>8,}"
            f"{summary.fraud_rate * 100:>9.4f}%{summary.time_min:>12,.0f}"
            f"{summary.time_max:>12,.0f}{summary.seconds_span / 3_600:>9.2f}"
            f"{f'{summary.row_id_min}-{summary.row_id_max}':>18}"
        )
    print()
    print(
        f"Duplicate policy    : {duplicates['policy']} - "
        f"{duplicates['duplicate_rows']:,} redundant duplicate row(s) in "
        f"{duplicates['duplicate_groups']:,} group(s), "
        f"{duplicates['duplicate_rows_involved']:,} rows involved, none dropped"
    )
    print(
        f"Cross-partition     : {duplicates['spanning_rows']:,} row(s) in "
        f"{duplicates['spanning_groups']:,} group(s) (reported, not removed)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Phase 4 pipeline and return a process exit code."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")

    try:
        frame = load_raw_transactions(args.data)
    except DatasetError as exc:
        logger.error("%s", exc)
        return 2

    validation = validate_transactions(frame)
    if not validation.is_valid:
        print(f"Validation: FAIL ({len(validation.errors)} error(s))", file=sys.stderr)
        for issue in validation.errors:
            print(f"  [{issue.code}] {issue.message}", file=sys.stderr)
        return 1
    logger.info(
        "Validation passed: 0 error(s), %d warning(s) — dataset unchanged", len(validation.warnings)
    )

    try:
        split_config = load_split_config(args.split_config)
        spec = load_feature_spec(args.feature_config)
        audit = assert_preprocessing_ready(frame)
        result = chronological_split(
            frame,
            split_config.fractions,
            time_column=split_config.time_column,
            label_column=split_config.label_column,
        )
        duplicates = duplicate_span_report(result)
        preprocessor = fit_preprocessor(result.train, spec)
        transformed = {
            name: preprocessor.transform(result.frames[name]) for name in PARTITION_NAMES
        }
    except (SplitError, FeatureSpecError, PreprocessingError, FeatureBuildError) as exc:
        logger.error("Phase 4 build failed: %s", exc)
        return 1

    output_dir = args.output_dir
    spec_path = _write_json(output_dir / "feature_spec.json", spec.as_dict())
    preprocessor_path = _write_json(output_dir / "preprocessor.json", preprocessor.as_dict())
    summary_path = _write_json(
        output_dir / "partition_summary.json",
        {
            "split": result.as_dict(),
            "preprocessing_audit": audit.as_dict(),
            "duplicates": duplicates.as_dict(),
            "features": {
                "count": len(spec.feature_names),
                "names": list(spec.feature_names),
            },
        },
    )

    partition_paths: list[Path] = []
    if not args.no_partitions:
        for name in PARTITION_NAMES:
            partition_paths.append(
                _export_partition(
                    result.frames[name],
                    transformed[name],
                    spec,
                    output_dir / f"{name}.csv.gz",
                )
            )

    _print_report(result, preprocessor, duplicates.as_dict(), spec)
    print()
    for path in (spec_path, preprocessor_path, summary_path, *partition_paths):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
