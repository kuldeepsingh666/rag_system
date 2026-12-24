"""Configuration, read from RAG_* environment variables or a .env file."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", env_file=".env", extra="ignore", populate_by_name=True
    )

    environment: Literal["development", "production"] = "production"
    api_keys: SecretStr = SecretStr("")
    database: Path = Path("data/rag.db")

    provider: Literal["openai", "offline"] = "openai"
    openai_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="OPENAI_API_KEY")
    chat_model: str = "gpt-6-luna"
    reasoning_effort: str = "low"  # leave empty for models without reasoning
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=64, le=3072)
    request_timeout_seconds: float = Field(default=30, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)

    chunk_chars: int = Field(default=800, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    top_k: int = Field(default=6, ge=1, le=20)
    candidates: int = Field(default=30, ge=5, le=200)

    max_upload_mb: int = Field(default=10, ge=1, le=200)
    requests_per_minute: int = Field(default=60, ge=1)

    @property
    def keys(self) -> tuple[str, ...]:
        raw = self.api_keys.get_secret_value()
        return tuple(key.strip() for key in raw.split(",") if key.strip())

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.provider == "openai" and not self.openai_api_key.get_secret_value():
            raise ValueError(
                "OPENAI_API_KEY is not set. Set it, or use RAG_PROVIDER=offline to run without one."
            )
        if self.chunk_overlap_chars >= self.chunk_chars:
            raise ValueError("RAG_CHUNK_OVERLAP_CHARS must be smaller than RAG_CHUNK_CHARS.")
        return self
