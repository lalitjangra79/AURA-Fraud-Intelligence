"""Download the ULB Credit Card Fraud Detection dataset from Kaggle, safely.

The script never fabricates data and never overwrites an existing file without an explicit
flag *and* confirmation. If the Kaggle CLI is unavailable or credentials are missing it prints
exact manual instructions and exits non-zero, so the caller knows the data was not fetched.

Examples:
    python scripts/download_data.py                 # download into data/raw/
    python scripts/download_data.py --instructions  # show manual steps only
    python scripts/download_data.py --overwrite     # replace an existing file (asks first)

Exit codes:
    0 -- file already present, or downloaded and verified
    1 -- download failed or checksum mismatch
    2 -- refused to overwrite without confirmation
    3 -- Kaggle CLI or credentials unavailable
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap for `python scripts/...`
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.loader import DatasetError, sha256_of_file  # noqa: E402
from src.ingestion.schema import (  # noqa: E402
    DATASET_CSV_NAME,
    DATASET_NAME,
    DATASET_SLUG,
    DATASET_URL,
)

logger = logging.getLogger("aura.download_data")

DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
EXIT_REFUSED = 2
EXIT_UNAVAILABLE = 3

MANUAL_INSTRUCTIONS = f"""\
{DATASET_NAME} — manual download
============================================================
1. Open {DATASET_URL}
2. Sign in to Kaggle and accept the dataset terms.
3. Download `creditcardfraud.zip` (about 150 MB).
4. Extract `{DATASET_CSV_NAME}` into data/raw/ so the path is:
       data/raw/{DATASET_CSV_NAME}
5. Skip if the file already exists — this script never overwrites data
   without an explicit --overwrite flag and a confirmation.

Kaggle CLI alternative
----------------------
    pip install kaggle
    # credentials: ~/.kaggle/kaggle.json, or KAGGLE_USERNAME / KAGGLE_KEY
    kaggle datasets download -d {DATASET_SLUG} -p data/raw --unzip

Then verify with:
    python scripts/generate_reports.py
"""


def confirm(prompt: str) -> bool:
    """Ask for a yes/no confirmation on stdin.

    Args:
        prompt: Question shown to the user.

    Returns:
        ``True`` only for an explicit ``y``/``yes``; a closed stdin counts as no.
    """
    try:
        answer = input(f"{prompt} [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def should_write(
    target: Path,
    *,
    overwrite: bool,
    assume_yes: bool,
    confirm_fn: Callable[[str], bool] = confirm,
) -> bool:
    """Decide whether the download may write to ``target``.

    Args:
        target: Destination CSV path.
        overwrite: Whether the caller explicitly allowed replacing the file.
        assume_yes: Whether the caller pre-confirmed the overwrite.
        confirm_fn: Confirmation callback, injectable for tests.

    Returns:
        ``True`` when the file is absent, or an existing file may be replaced.
    """
    if not target.exists():
        return True
    if not overwrite:
        return False
    if assume_yes:
        return True
    return confirm_fn(f"{target} already exists. Replace it?")


def kaggle_cli() -> str | None:
    """Return the path of the Kaggle CLI executable, or ``None`` when it is not installed."""
    return shutil.which("kaggle")


def download_with_kaggle(
    destination: Path,
    *,
    cli: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path:
    """Download and unzip the dataset with the Kaggle CLI.

    Args:
        destination: Directory that receives ``creditcard.csv``.
        cli: Path of the ``kaggle`` executable.
        runner: Subprocess runner, injectable for tests.

    Returns:
        Path of the extracted CSV.

    Raises:
        RuntimeError: If the CLI fails or the expected CSV is missing afterwards.
    """
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        cli,
        "datasets",
        "download",
        "-d",
        DATASET_SLUG,
        "-p",
        str(destination),
        "--unzip",
    ]
    logger.info("Running: %s", " ".join(command))
    completed = runner(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"Kaggle CLI exited with code {completed.returncode}. {detail} "
            "Check that ~/.kaggle/kaggle.json exists and that you accepted the dataset terms."
        )

    target = destination / DATASET_CSV_NAME
    if not target.is_file():
        raise RuntimeError(
            f"Kaggle CLI finished but {target} does not exist. "
            "Download the archive manually and extract creditcard.csv into data/raw/."
        )
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the ULB Credit Card Fraud Detection dataset.",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory for the CSV (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing creditcard.csv (asks for confirmation).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive overwrite confirmation (use with --overwrite).",
    )
    parser.add_argument(
        "--instructions",
        action="store_true",
        help="Print manual download instructions and exit without downloading.",
    )
    parser.add_argument(
        "--expect-sha256",
        default=None,
        help="Optional expected SHA-256; the download fails if the digest differs.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the download command and return a process exit code."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")

    if args.instructions:
        print(MANUAL_INSTRUCTIONS)
        return 0

    destination: Path = args.destination
    target = destination / DATASET_CSV_NAME

    if not should_write(target, overwrite=args.overwrite, assume_yes=args.yes):
        if target.exists():
            print(
                f"{target} already exists — not overwriting. "
                "Pass --overwrite (and confirm) to replace it."
            )
            return 0
        print("Overwrite was not confirmed; nothing was downloaded.")
        return EXIT_REFUSED

    cli = kaggle_cli()
    if cli is None:
        print("Kaggle CLI not found.\n")
        print(MANUAL_INSTRUCTIONS)
        return EXIT_UNAVAILABLE

    try:
        downloaded = download_with_kaggle(destination, cli=cli)
    except RuntimeError as exc:
        logger.error("%s", exc)
        print(MANUAL_INSTRUCTIONS)
        return 1

    if downloaded.stat().st_size == 0:
        logger.error("Downloaded file is empty: %s", downloaded)
        return 1

    try:
        digest = sha256_of_file(downloaded)
    except (DatasetError, OSError) as exc:
        logger.error("Could not fingerprint the downloaded file: %s", exc)
        return 1

    print(f"Downloaded {downloaded} ({downloaded.stat().st_size:,} bytes)")
    print(f"SHA-256: {digest}")

    if args.expect_sha256 is not None and digest.lower() != args.expect_sha256.lower():
        logger.error("SHA-256 mismatch: expected %s", args.expect_sha256)
        return 1

    print("Next: python scripts/generate_reports.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
