"""Locate, fingerprint and load the raw transaction CSV.

This is the only module that reads ``data/raw``. It never writes to the raw directory and never
mutates the loaded frame: downstream stages receive an untouched copy of what is on disk.

A missing, empty or unparsable file raises a :class:`DatasetError` subclass with an actionable
message instead of returning a partial frame, so a corrupted download can never masquerade as
data.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE: int = 1024 * 1024


class DatasetError(RuntimeError):
    """Base class for dataset acquisition and loading failures."""


class DatasetNotFoundError(DatasetError):
    """Raised when the expected dataset file does not exist."""


class DatasetReadError(DatasetError):
    """Raised when the dataset file exists but cannot be parsed."""


@dataclass(frozen=True)
class FileFingerprint:
    """Identity of a dataset file on disk.

    Attributes:
        path: File location as provided by the caller.
        size_bytes: File size in bytes.
        sha256: Lower-case hex SHA-256 digest of the file contents.
    """

    path: Path
    size_bytes: int
    sha256: str

    def as_dict(self) -> dict[str, str | int]:
        """Return a JSON-serialisable representation."""
        return {
            "file_name": self.path.name,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


def sha256_of_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute the SHA-256 digest of a file without loading it fully into memory.

    Args:
        path: File to hash.
        chunk_size: Read granularity in bytes.

    Returns:
        Lower-case hexadecimal digest.

    Raises:
        DatasetNotFoundError: If ``path`` is not an existing regular file.
        OSError: If the file cannot be read.
    """
    if not path.is_file():
        raise DatasetNotFoundError(f"Dataset file not found: {path.resolve()}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> FileFingerprint:
    """Return the size and SHA-256 identity of ``path``.

    Args:
        path: File to inspect.
        chunk_size: Read granularity used for hashing.

    Returns:
        A :class:`FileFingerprint` for the file.

    Raises:
        DatasetNotFoundError: If ``path`` does not exist.
        OSError: If the file cannot be read.
    """
    if not path.is_file():
        raise DatasetNotFoundError(f"Dataset file not found: {path.resolve()}")

    return FileFingerprint(
        path=path,
        size_bytes=path.stat().st_size,
        sha256=sha256_of_file(path, chunk_size=chunk_size),
    )


def load_raw_transactions(
    path: Path,
    *,
    nrows: int | None = None,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Load the raw transaction CSV without modifying it.

    Args:
        path: Location of the CSV (typically ``data/raw/creditcard.csv``).
        nrows: Optional row limit, useful for head-only inspection in tests.
        usecols: Optional column subset; all 31 columns are read by default.

    Returns:
        The transaction frame in file order. Dtypes are left as pandas infers them so that
        schema validation can detect unexpected type changes.

    Raises:
        DatasetNotFoundError: If the file is absent.
        DatasetReadError: If the file is empty, unparsable or has no usable columns.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise DatasetNotFoundError(
            f"Dataset file not found: {resolved.resolve()}. "
            "Download creditcard.csv from Kaggle (see README) and place it at that path."
        )

    if resolved.stat().st_size == 0:
        raise DatasetReadError(
            f"Dataset file is empty (0 bytes): {resolved.resolve()}. "
            "Delete it and download the dataset again."
        )

    try:
        frame = pd.read_csv(resolved, nrows=nrows, usecols=usecols)
    except pd.errors.EmptyDataError as exc:
        raise DatasetReadError(
            f"Dataset file contains no parseable CSV data: {resolved.resolve()}."
        ) from exc
    except pd.errors.ParserError as exc:
        raise DatasetReadError(
            f"Dataset file is not a valid CSV ({exc}): {resolved.resolve()}. "
            "The download is probably truncated or corrupted; download it again."
        ) from exc
    except UnicodeDecodeError as exc:
        raise DatasetReadError(
            f"Dataset file is not UTF-8 text: {resolved.resolve()}. "
            "It may be a ZIP archive; extract creditcard.csv from it first."
        ) from exc
    except OSError as exc:
        raise DatasetReadError(f"Could not read dataset file {resolved.resolve()}: {exc}") from exc

    if frame.shape[1] == 0 or len(frame.columns) == 0:
        raise DatasetReadError(f"Dataset file has no usable columns: {resolved.resolve()}.")

    logger.info(
        "Loaded raw transactions from %s (rows=%d, columns=%d)",
        resolved.resolve(),
        frame.shape[0],
        frame.shape[1],
    )
    return frame
