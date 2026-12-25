"""Configuration, read from environment variables or a .env file."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_system.catalog import Access
from rag_system.http import httpx_sender
from rag_system.models import Tuning

NO_MODEL = (
    "No model is set up. Set OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY, "
    "or RAG_CHAT_MODELS=offline/quoting to run without one."
)


class Settings(Tuning, BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", env_file=".env", extra="ignore", populate_by_name=True
    )

    environment: Literal["development", "production"] = "production"
    api_keys: SecretStr = SecretStr("")
    database: Path = Path("data/rag.db")

    openai_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias="ANTHROPIC_API_KEY"
    )
    gemini_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GEMINI_API_KEY")
    custom_url: str = ""  # any server with OpenAI's API, such as http://localhost:11434/v1
    custom_api_key: SecretStr = SecretStr("")

    chat_models: str = ""  # comma-separated ids; empty offers every model there is a key for
    embedding_model: str = ""  # an id, or "none"; empty picks one there is a key for
    reasoning_effort: Literal["", "low", "medium", "high"] = "low"
    request_timeout_seconds: float = Field(default=60, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)

    docling_models: Path = Path("data/docling")  # where `rag setup-scans` puts them
    max_upload_mb: int = Field(default=10, ge=1, le=200)
    requests_per_minute: int = Field(default=60, ge=1)

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys that callers of this app's own API can use."""
        raw = self.api_keys.get_secret_value()
        return tuple(key.strip() for key in raw.split(",") if key.strip())

    def access(self) -> Access:
        return Access(
            keys={
                "openai": self.openai_api_key.get_secret_value(),
                "anthropic": self.anthropic_api_key.get_secret_value(),
                "google": self.gemini_api_key.get_secret_value(),
                "custom": self.custom_api_key.get_secret_value(),
            },
            send=httpx_sender(self.request_timeout_seconds),
            custom_url=self.custom_url,
            effort=self.reasoning_effort,
            max_retries=self.max_retries,
        )

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.chunk_overlap_chars >= self.chunk_chars:
            raise ValueError("RAG_CHUNK_OVERLAP_CHARS must be smaller than RAG_CHUNK_CHARS.")
        return self
