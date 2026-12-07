"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the AURA API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = Field(default="development", alias="ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    random_seed: int = Field(default=42, alias="RANDOM_SEED")

    data_raw_dir: Path = Field(default=Path("data/raw"), alias="DATA_RAW_DIR")
    data_processed_dir: Path = Field(default=Path("data/processed"), alias="DATA_PROCESSED_DIR")
    artifacts_dir: Path = Field(default=Path("artifacts"), alias="ARTIFACTS_DIR")
    bundle_dir: Path = Field(
        default=Path("artifacts/models/phase6_selected"), alias="MODEL_BUNDLE_DIR"
    )
    dataset_path: Path = Field(
        default=Path("data/raw/creditcard.csv"), alias="CREDITCARD_DATA_FILE"
    )

    database_url: str = Field(
        default="postgresql+psycopg://aura:change_me_local_only@localhost:5432/aura",
        alias="DATABASE_URL",
    )
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins: str = Field(default="http://localhost:3000", alias="API_CORS_ORIGINS")

    decision_threshold: float | None = Field(default=None, alias="DECISION_THRESHOLD")

    @field_validator("decision_threshold", mode="before")
    @classmethod
    def _empty_threshold_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    model_version_override: str | None = Field(default=None, alias="MODEL_VERSION")

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
