"""
Unit tests for configuration management.
"""

import os
import pytest
from pydantic import ValidationError
from selective_forgetting.core.config import Settings


class TestSettings:
    """Tests for Settings model"""

    def test_default_values(self):
        """Test that default values are set correctly"""
        settings = Settings()

        # LLM defaults
        assert settings.llm_provider == "anthropic"
        assert settings.llm_model == "claude-sonnet-4-20250514"
        assert settings.llm_temperature == 0.0
        assert settings.llm_api_key is None
        assert settings.llm_base_url is None

        # ChromaDB defaults
        assert settings.chroma_persist_dir == "./chroma_db"

        # Decay defaults
        assert settings.decay_lambda_t == 0.01
        assert settings.decay_lambda_a == 0.3
        assert settings.decay_alpha == 0.5

        # Pruning defaults
        assert settings.prune_threshold == 0.15
        assert settings.prune_interval_hours == 6

        # Conflict detection defaults
        assert settings.conflict_similarity_threshold == 0.75

        # Audit defaults
        assert settings.audit_window_days == 30

    def test_custom_values(self):
        """Test creating settings with custom values"""
        settings = Settings(
            llm_provider="openai",
            llm_model="gpt-4",
            llm_temperature=0.5,
            llm_api_key="test-key",
            decay_alpha=0.7,
            prune_threshold=0.2
        )

        assert settings.llm_provider == "openai"
        assert settings.llm_model == "gpt-4"
        assert settings.llm_temperature == 0.5
        assert settings.llm_api_key == "test-key"
        assert settings.decay_alpha == 0.7
        assert settings.prune_threshold == 0.2

    def test_llm_provider_validation(self):
        """Test that llm_provider must be one of the valid options"""
        # Valid providers
        valid_providers = ["anthropic", "openai", "ollama", "groq", "openai-compatible"]
        for provider in valid_providers:
            settings = Settings(llm_provider=provider)
            assert settings.llm_provider == provider

        # Invalid provider
        with pytest.raises(ValidationError):
            Settings(llm_provider="invalid_provider")

    def test_llm_temperature_range(self):
        """Test that llm_temperature is validated to be between 0 and 2"""
        # Valid values
        Settings(llm_temperature=0.0)
        Settings(llm_temperature=1.0)
        Settings(llm_temperature=2.0)

        # Invalid values
        with pytest.raises(ValidationError):
            Settings(llm_temperature=-0.1)

        with pytest.raises(ValidationError):
            Settings(llm_temperature=2.1)

    def test_decay_lambda_t_positive(self):
        """Test that decay_lambda_t must be positive"""
        Settings(decay_lambda_t=0.01)
        Settings(decay_lambda_t=1.0)

        with pytest.raises(ValidationError):
            Settings(decay_lambda_t=0.0)

        with pytest.raises(ValidationError):
            Settings(decay_lambda_t=-0.1)

    def test_decay_lambda_a_positive(self):
        """Test that decay_lambda_a must be positive"""
        Settings(decay_lambda_a=0.3)
        Settings(decay_lambda_a=1.0)

        with pytest.raises(ValidationError):
            Settings(decay_lambda_a=0.0)

        with pytest.raises(ValidationError):
            Settings(decay_lambda_a=-0.1)

    def test_decay_alpha_range(self):
        """Test that decay_alpha is validated to be between 0 and 1"""
        # Valid values
        Settings(decay_alpha=0.0)
        Settings(decay_alpha=0.5)
        Settings(decay_alpha=1.0)

        # Invalid values
        with pytest.raises(ValidationError):
            Settings(decay_alpha=-0.1)

        with pytest.raises(ValidationError):
            Settings(decay_alpha=1.1)

    def test_prune_threshold_range(self):
        """Test that prune_threshold is validated to be between 0 and 1"""
        # Valid values
        Settings(prune_threshold=0.0)
        Settings(prune_threshold=0.5)
        Settings(prune_threshold=1.0)

        # Invalid values
        with pytest.raises(ValidationError):
            Settings(prune_threshold=-0.1)

        with pytest.raises(ValidationError):
            Settings(prune_threshold=1.1)

    def test_prune_interval_hours_positive(self):
        """Test that prune_interval_hours must be positive"""
        Settings(prune_interval_hours=1)
        Settings(prune_interval_hours=24)

        with pytest.raises(ValidationError):
            Settings(prune_interval_hours=0)

        with pytest.raises(ValidationError):
            Settings(prune_interval_hours=-1)

    def test_conflict_similarity_threshold_range(self):
        """Test that conflict_similarity_threshold is validated to be between 0 and 1"""
        # Valid values
        Settings(conflict_similarity_threshold=0.0)
        Settings(conflict_similarity_threshold=0.75)
        Settings(conflict_similarity_threshold=1.0)

        # Invalid values
        with pytest.raises(ValidationError):
            Settings(conflict_similarity_threshold=-0.1)

        with pytest.raises(ValidationError):
            Settings(conflict_similarity_threshold=1.1)

    def test_audit_window_days_positive(self):
        """Test that audit_window_days must be positive"""
        Settings(audit_window_days=1)
        Settings(audit_window_days=90)

        with pytest.raises(ValidationError):
            Settings(audit_window_days=0)

        with pytest.raises(ValidationError):
            Settings(audit_window_days=-1)

    def test_environment_variable_loading(self, monkeypatch, tmp_path):
        """Test that settings can be loaded from environment variables"""
        # Set environment variables
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("LLM_MODEL", "gpt-4-turbo")
        monkeypatch.setenv("LLM_API_KEY", "env-test-key")
        monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
        monkeypatch.setenv("DECAY_ALPHA", "0.6")
        monkeypatch.setenv("PRUNE_THRESHOLD", "0.25")

        # Create settings without env_file to use only environment variables
        settings = Settings(_env_file=None)

        assert settings.llm_provider == "openai"
        assert settings.llm_model == "gpt-4-turbo"
        assert settings.llm_api_key == "env-test-key"
        assert settings.llm_temperature == 0.7
        assert settings.decay_alpha == 0.6
        assert settings.prune_threshold == 0.25

    def test_env_file_loading(self, tmp_path):
        """Test that settings can be loaded from .env file"""
        env_file = tmp_path / ".env"
        env_file.write_text(
            "LLM_PROVIDER=groq\n"
            "LLM_MODEL=llama-3-8b\n"
            "LLM_API_KEY=file-test-key\n"
            "DECAY_ALPHA=0.8\n"
        )

        settings = Settings(_env_file=str(env_file))

        assert settings.llm_provider == "groq"
        assert settings.llm_model == "llama-3-8b"
        assert settings.llm_api_key == "file-test-key"
        assert settings.decay_alpha == 0.8

    def test_case_insensitive_env_vars(self, monkeypatch):
        """Test that environment variables are case-insensitive"""
        monkeypatch.setenv("llm_provider", "ollama")  # lowercase
        monkeypatch.setenv("LLM_MODEL", "llama3")     # uppercase
        monkeypatch.setenv("Llm_Temperature", "0.3")  # mixed case

        settings = Settings(_env_file=None)

        assert settings.llm_provider == "ollama"
        assert settings.llm_model == "llama3"
        assert settings.llm_temperature == 0.3

    def test_extra_fields_ignored(self):
        """Test that extra fields are ignored"""
        # Should not raise error for unknown fields
        settings = Settings(unknown_field="value", another_unknown=123)
        assert not hasattr(settings, "unknown_field")
        assert not hasattr(settings, "another_unknown")

    def test_ollama_api_key_optional(self):
        """Test that API key is optional for Ollama provider"""
        settings = Settings(
            llm_provider="ollama",
            llm_api_key=None
        )
        assert settings.llm_provider == "ollama"
        assert settings.llm_api_key is None

    def test_openai_compatible_with_base_url(self):
        """Test openai-compatible provider with custom base URL"""
        settings = Settings(
            llm_provider="openai-compatible",
            llm_base_url="https://api.custom.com/v1",
            llm_api_key="custom-key"
        )
        assert settings.llm_provider == "openai-compatible"
        assert settings.llm_base_url == "https://api.custom.com/v1"
        assert settings.llm_api_key == "custom-key"
