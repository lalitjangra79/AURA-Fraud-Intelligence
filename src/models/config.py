"""Load and validate ``configs/models.yaml``.

The configuration fixes the comparison rule: candidates are ranked on validation average
precision, the threshold is explicit, and no key can point the comparison at the test partition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

from src.models.base import ALLOWED_RANKING_METRICS, SUPPORTED_MODELS, ModelConfig, ModelError

DEFAULT_MODELS_CONFIG: Final[Path] = Path("configs/models.yaml")


@dataclass(frozen=True)
class ModelsConfig:
    """Validated Phase 5 training configuration.

    Attributes:
        random_seed: Seed applied to every estimator.
        threshold: Decision threshold recorded with every evaluation.
        primary_metric: Ranking metric; Phase 5 requires average precision.
        models: Enabled candidates keyed by name.
    """

    random_seed: int
    threshold: float
    primary_metric: str
    models: dict[str, ModelConfig] = field(default_factory=dict)

    def validate(self) -> None:
        """Check the configuration can drive a leakage-free comparison.

        Raises:
            ModelError: If the metric is not allowed, the threshold is out of range, no model is
                enabled, or a candidate name is unsupported.
        """
        if self.primary_metric not in ALLOWED_RANKING_METRICS:
            raise ModelError(
                f"primary_metric must be one of {list(ALLOWED_RANKING_METRICS)}, "
                f"found {self.primary_metric!r}"
            )
        if not 0.0 <= self.threshold <= 1.0:
            raise ModelError(f"threshold must be in [0, 1], found {self.threshold!r}")
        if self.random_seed < 0:
            raise ModelError(f"random_seed must be non-negative, found {self.random_seed}")
        if not self.models:
            raise ModelError("no models are enabled in the configuration")
        for name, config in self.models.items():
            if name not in SUPPORTED_MODELS:
                raise ModelError(f"unsupported model {name!r}; supported: {list(SUPPORTED_MODELS)}")
            config.validate()


def load_models_config(path: Path | str = DEFAULT_MODELS_CONFIG) -> ModelsConfig:
    """Read and validate the training configuration.

    Args:
        path: YAML file location.

    Returns:
        The validated configuration.

    Raises:
        ModelError: If the file is missing, is not valid YAML, or fails validation.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise ModelError(
            f"model configuration not found: {resolved.resolve()}. "
            "Use configs/models.yaml or pass --models-config."
        )
    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ModelError(f"invalid YAML in {resolved.resolve()}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelError(f"model configuration must be a mapping: {resolved.resolve()}")

    allowed = {"random_seed", "threshold", "primary_metric", "models"}
    unknown = set(payload) - allowed
    if unknown:
        raise ModelError(
            f"unknown model-configuration key(s): {sorted(unknown)}. Allowed: {sorted(allowed)}"
        )

    seed = payload.get("random_seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ModelError(f"random_seed must be an integer, found {seed!r}")

    models_payload = payload.get("models")
    if not isinstance(models_payload, dict):
        raise ModelError("model configuration must define a 'models' mapping")

    models: dict[str, ModelConfig] = {}
    for name, raw in models_payload.items():
        if not isinstance(raw, dict):
            raise ModelError(f"model '{name}' must be a mapping with 'enabled' and 'params'")
        unknown_model_keys = set(raw) - {"enabled", "params"}
        if unknown_model_keys:
            raise ModelError(
                f"unknown key(s) for model '{name}': {sorted(unknown_model_keys)}. "
                "Allowed: ['enabled', 'params']"
            )
        if not bool(raw.get("enabled", True)):
            continue
        params = raw.get("params", {})
        if not isinstance(params, dict):
            raise ModelError(f"'params' for model '{name}' must be a mapping")
        models[str(name)] = ModelConfig(
            name=str(name),
            params={str(key): value for key, value in params.items()},
            random_seed=seed,
        )

    config = ModelsConfig(
        random_seed=seed,
        threshold=float(payload.get("threshold", 0.5)),
        primary_metric=str(payload.get("primary_metric", "average_precision")),
        models=models,
    )
    config.validate()
    return config


def config_as_dict(config: ModelsConfig) -> dict[str, Any]:
    """Return a JSON-serialisable representation of the configuration."""
    return {
        "random_seed": config.random_seed,
        "threshold": config.threshold,
        "primary_metric": config.primary_metric,
        "models": {name: model.as_dict() for name, model in config.models.items()},
    }
