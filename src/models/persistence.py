"""Model bundle persistence.

A bundle is a directory holding the fitted estimator (``model.joblib``) and ``metadata.json``.
The metadata records everything needed to audit a prediction later: the feature specification and
its exact column order, the scaler payload, the dataset SHA-256, a fingerprint of the Phase 4
preprocessing artefact, the training configuration, the seed, library versions, the validation
metrics and the training timestamp.

**Security warning.** ``joblib``/``pickle`` files deserialize arbitrary Python objects and can
execute code when loaded. Only load bundles this project created on this machine (or from a
source you fully trust). Never point the loader at a downloaded or user-supplied artefact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any, Final

import joblib

from src.models.base import ModelError, TrainingResult

BUNDLE_VERSION: Final[str] = "1"
MODEL_FILENAME: Final[str] = "model.joblib"
METADATA_FILENAME: Final[str] = "metadata.json"
ARTIFACT_SECURITY_WARNING: Final[str] = (
    "joblib/pickle artefacts deserialize arbitrary code. Load only bundles produced by this "
    "project on a trusted machine; never load a downloaded or user-supplied model file."
)


class BundleError(ModelError):
    """Raised when a model bundle is missing, inconsistent or untrusted."""


@dataclass(frozen=True)
class LoadedBundle:
    """A reloaded model plus its recorded contract.

    Attributes:
        estimator: Deserialized fitted estimator.
        metadata: Parsed ``metadata.json``.
        feature_names: Feature order recorded at training time.
    """

    estimator: Any
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]


def sha256_text(text: str) -> str:
    """Return the SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(
    result: TrainingResult,
    *,
    feature_spec: dict[str, Any],
    preprocessor_payload: dict[str, Any],
    dataset_sha256: str,
    preprocessing_sha256: str,
    output_dir: Path,
    library_versions: dict[str, str],
    model_version: str | None = None,
) -> Path:
    """Persist one trained model and its metadata.

    Args:
        result: Training outcome to save.
        feature_spec: Serialised Phase 4 feature specification.
        preprocessor_payload: Serialised Phase 4 fitted preprocessor.
        dataset_sha256: SHA-256 of the raw CSV used for training.
        preprocessing_sha256: SHA-256 of the Phase 4 preprocessing artefact.
        output_dir: Root artefact directory; the bundle is written to ``output_dir/model_name``.
        library_versions: Package versions recorded for reproducibility.
        model_version: Optional explicit version label.

    Returns:
        The bundle directory.

    Raises:
        BundleError: If required provenance is missing or the write fails.
    """
    if not dataset_sha256 or not preprocessing_sha256:
        raise BundleError("dataset and preprocessing fingerprints are required")
    expected_names = list(feature_spec.get("feature_names", []))
    if not expected_names:
        raise BundleError("feature specification has no feature_names")

    bundle_dir = Path(output_dir) / result.model_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "model_name": result.model_name,
        "model_version": model_version or f"phase5-{result.model_name}-1",
        "trained_at_utc": result.trained_at.astimezone(UTC).isoformat(),
        "training_seconds": result.training_seconds,
        "config": result.config.as_dict(),
        "threshold": result.validation_metrics.threshold,
        "feature_names": list(result.feature_names),
        "feature_count": len(result.feature_names),
        "target": feature_spec.get("target"),
        "feature_spec": feature_spec,
        "preprocessor": preprocessor_payload,
        "dataset_sha256": dataset_sha256,
        "preprocessing_sha256": preprocessing_sha256,
        "train_rows": result.train_rows,
        "train_positive": result.train_positive,
        "train_negative": result.train_negative,
        "validation_metrics": result.validation_metrics.as_dict(),
        "library_versions": dict(library_versions),
        "prediction_contract": (
            "Provide columns exactly in feature_names order; the preprocessor must be the one "
            "recorded here. Output is P(fraud) in [0, 1]."
        ),
        "artifact_security": ARTIFACT_SECURITY_WARNING,
        "test_partition_used": False,
    }

    try:
        joblib.dump(result.estimator, bundle_dir / MODEL_FILENAME)
        (bundle_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise BundleError(f"could not write the model bundle to {bundle_dir}: {exc}") from exc
    return bundle_dir


def load_bundle(path: Path | str) -> LoadedBundle:
    """Load and verify a bundle written by :func:`save_bundle`.

    Args:
        path: Bundle directory or the ``model.joblib`` file inside it.

    Returns:
        The reloaded estimator and metadata.

    Raises:
        BundleError: If files are missing, metadata is malformed, the feature contract is
            inconsistent, or the estimator does not accept the recorded feature count.

    Security:
        Only call this on a trusted local artefact. See the module warning.
    """
    resolved = Path(path)
    bundle_dir = resolved.parent if resolved.name == MODEL_FILENAME else resolved
    model_path = bundle_dir / MODEL_FILENAME
    metadata_path = bundle_dir / METADATA_FILENAME

    for required in (model_path, metadata_path):
        if not required.is_file():
            raise BundleError(
                f"model bundle is incomplete: {required} is missing. "
                "Run scripts/train_models.py to create it."
            )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"could not read {metadata_path}: {exc}") from exc

    feature_names = metadata.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise BundleError("metadata.json has no feature_names list")
    if metadata.get("bundle_version") != BUNDLE_VERSION:
        raise BundleError(
            f"unsupported bundle_version {metadata.get('bundle_version')!r}; "
            f"expected {BUNDLE_VERSION!r}"
        )
    if not metadata.get("dataset_sha256") or not metadata.get("preprocessing_sha256"):
        raise BundleError("metadata.json is missing dataset or preprocessing fingerprints")

    try:
        estimator = joblib.load(model_path)
    except (OSError, ValueError) as exc:
        raise BundleError(f"could not deserialize {model_path}: {exc}") from exc

    n_features = getattr(estimator, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(feature_names):
        raise BundleError(
            f"estimator expects {n_features} features but metadata records "
            f"{len(feature_names)}; the bundle is inconsistent"
        )

    return LoadedBundle(
        estimator=estimator,
        metadata=metadata,
        feature_names=tuple(str(name) for name in feature_names),
    )
