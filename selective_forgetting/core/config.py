"""
Configuration management using Pydantic BaseSettings.
All settings are configurable via environment variables.
"""

from typing import Literal, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # LLM Provider Configuration
    llm_provider: Literal["anthropic", "openai", "ollama", "groq", "openai-compatible"] = Field(
        default="anthropic",
        description="LLM provider to use for conflict detection"
    )

    llm_api_key: Optional[str] = Field(
        default=None,
        description="API key for LLM provider (not required for local models)"
    )

    llm_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Model name to use for conflict detection"
    )

    llm_base_url: Optional[str] = Field(
        default=None,
        description="Custom API base URL for OpenAI-compatible APIs"
    )

    llm_temperature: float = Field(
        default=0.0,
        description="Temperature for LLM calls",
        ge=0.0,
        le=2.0
    )

    # ChromaDB Configuration
    chroma_persist_dir: str = Field(
        default="./chroma_db",
        description="Local ChromaDB storage path"
    )

    # Decay Engine Parameters
    decay_lambda_t: float = Field(
        default=0.01,
        description="Time decay rate (half-life ~69 days)",
        gt=0.0
    )

    decay_lambda_a: float = Field(
        default=0.3,
        description="Access decay rate",
        gt=0.0
    )

    decay_alpha: float = Field(
        default=0.5,
        description="Weight between time and access components",
        ge=0.0,
        le=1.0
    )

    # Pruning Configuration
    prune_threshold: float = Field(
        default=0.15,
        description="Minimum decay_score to retain a memory",
        ge=0.0,
        le=1.0
    )

    prune_interval_hours: int = Field(
        default=6,
        description="How often the orchestrator runs",
        gt=0
    )

    # Conflict Detection
    conflict_similarity_threshold: float = Field(
        default=0.75,
        description="Cosine similarity cutoff for LLM conflict checks",
        ge=0.0,
        le=1.0
    )

    # Audit Configuration
    audit_window_days: int = Field(
        default=30,
        description="How long soft-deleted memories are retained",
        gt=0
    )

    @field_validator("llm_api_key")
    @classmethod
    def validate_api_key(cls, v: Optional[str], info) -> Optional[str]:
        """Validate that API key is provided when required."""
        # Get provider from the validation context
        provider = info.data.get("llm_provider", "anthropic")

        # API key not required for Ollama
        if provider == "ollama":
            return v

        # For other providers, API key is typically required
        # But we'll allow it to be None and let the LLM client raise an error
        # This allows for more flexible configuration
        return v


# Global settings instance
settings = Settings()
