"""
Unit tests for LLM base client and factory.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from selective_forgetting.core.config import Settings
from selective_forgetting.llm.base import LLMClient, LLMError, LLMConfigError, LLMCallError
from selective_forgetting.llm.factory import get_llm_client


class MockLLMClient(LLMClient):
    """Mock LLM client for testing"""

    def __init__(self, model: str, temperature: float = 0.0, fail_times: int = 0):
        super().__init__(model, temperature)
        self.call_count = 0
        self.fail_times = fail_times

    async def generate(self, system: str, user: str) -> str:
        self.call_count += 1
        if self.call_count <= self.fail_times:
            raise LLMCallError(f"Mock failure {self.call_count}")
        return f"Mock response to: {user}"


class TestLLMClient:
    """Tests for LLMClient base class"""

    def test_initialization(self):
        """Test LLM client initialization"""
        client = MockLLMClient(model="test-model", temperature=0.5)
        assert client.model == "test-model"
        assert client.temperature == 0.5

    @pytest.mark.asyncio
    async def test_generate_success(self):
        """Test successful generation"""
        client = MockLLMClient(model="test-model")
        response = await client.generate(system="System", user="User")
        assert response == "Mock response to: User"
        assert client.call_count == 1

    @pytest.mark.asyncio
    async def test_generate_with_retry_success(self):
        """Test successful generation with retry wrapper"""
        client = MockLLMClient(model="test-model")
        response = await client.generate_with_retry(system="System", user="User")
        assert response == "Mock response to: User"
        assert client.call_count == 1

    @pytest.mark.asyncio
    async def test_generate_with_retry_one_failure(self):
        """Test retry logic with one failure"""
        client = MockLLMClient(model="test-model", fail_times=1)
        response = await client.generate_with_retry(
            system="System",
            user="User",
            max_retries=3
        )
        assert response == "Mock response to: User"
        assert client.call_count == 2  # Failed once, succeeded on retry

    @pytest.mark.asyncio
    async def test_generate_with_retry_multiple_failures(self):
        """Test retry logic with multiple failures then success"""
        client = MockLLMClient(model="test-model", fail_times=2)
        response = await client.generate_with_retry(
            system="System",
            user="User",
            max_retries=3
        )
        assert response == "Mock response to: User"
        assert client.call_count == 3  # Failed twice, succeeded on third attempt

    @pytest.mark.asyncio
    async def test_generate_with_retry_all_failures(self):
        """Test retry logic when all attempts fail"""
        client = MockLLMClient(model="test-model", fail_times=10)
        with pytest.raises(LLMCallError):
            await client.generate_with_retry(
                system="System",
                user="User",
                max_retries=3
            )
        assert client.call_count == 3  # All 3 attempts failed


class TestLLMFactory:
    """Tests for LLM client factory"""

    def test_get_anthropic_client(self, monkeypatch):
        """Test creating Anthropic client"""
        # Mock the Anthropic client import to avoid needing real API key
        mock_anthropic = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.AnthropicClient",
            mock_anthropic
        )

        settings = Settings(
            llm_provider="anthropic",
            llm_model="claude-3-sonnet",
            llm_api_key="test-key",
            llm_temperature=0.5
        )

        get_llm_client(settings)

        mock_anthropic.assert_called_once_with(
            api_key="test-key",
            model="claude-3-sonnet",
            temperature=0.5
        )

    def test_get_openai_client(self, monkeypatch):
        """Test creating OpenAI client"""
        mock_openai = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.OpenAIClient",
            mock_openai
        )

        settings = Settings(
            llm_provider="openai",
            llm_model="gpt-4",
            llm_api_key="test-key",
            llm_temperature=0.7
        )

        get_llm_client(settings)

        mock_openai.assert_called_once_with(
            api_key="test-key",
            model="gpt-4",
            temperature=0.7
        )

    def test_get_ollama_client(self, monkeypatch):
        """Test creating Ollama client"""
        mock_ollama = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.OllamaClient",
            mock_ollama
        )

        settings = Settings(
            llm_provider="ollama",
            llm_model="llama3",
            llm_temperature=0.0
        )

        get_llm_client(settings)

        mock_ollama.assert_called_once_with(
            model="llama3",
            temperature=0.0,
            base_url="http://localhost:11434"  # Default
        )

    def test_get_ollama_client_custom_url(self, monkeypatch):
        """Test creating Ollama client with custom base URL"""
        mock_ollama = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.OllamaClient",
            mock_ollama
        )

        settings = Settings(
            llm_provider="ollama",
            llm_model="llama3",
            llm_base_url="http://custom:8080",
            llm_temperature=0.0
        )

        get_llm_client(settings)

        mock_ollama.assert_called_once_with(
            model="llama3",
            temperature=0.0,
            base_url="http://custom:8080"
        )

    def test_get_groq_client(self, monkeypatch):
        """Test creating Groq client"""
        mock_groq = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.GroqClient",
            mock_groq
        )

        settings = Settings(
            llm_provider="groq",
            llm_model="mixtral-8x7b",
            llm_api_key="test-key",
            llm_temperature=0.3
        )

        get_llm_client(settings)

        mock_groq.assert_called_once_with(
            api_key="test-key",
            model="mixtral-8x7b",
            temperature=0.3
        )

    def test_get_openai_compatible_client(self, monkeypatch):
        """Test creating OpenAI-compatible client"""
        mock_compatible = MagicMock()
        monkeypatch.setattr(
            "selective_forgetting.llm.factory.OpenAICompatibleClient",
            mock_compatible
        )

        settings = Settings(
            llm_provider="openai-compatible",
            llm_model="custom-model",
            llm_api_key="test-key",
            llm_base_url="https://custom-api.com/v1",
            llm_temperature=0.5
        )

        get_llm_client(settings)

        mock_compatible.assert_called_once_with(
            api_key="test-key",
            model="custom-model",
            base_url="https://custom-api.com/v1",
            temperature=0.5
        )

    def test_get_openai_compatible_client_missing_base_url(self):
        """Test that OpenAI-compatible requires base URL"""
        settings = Settings(
            llm_provider="openai-compatible",
            llm_model="custom-model",
            llm_api_key="test-key"
            # Missing llm_base_url
        )

        with pytest.raises(LLMConfigError) as exc_info:
            get_llm_client(settings)

        assert "LLM_BASE_URL must be set" in str(exc_info.value)

    def test_get_client_unsupported_provider(self):
        """Test that unsupported provider raises error"""
        settings = Settings(
            llm_provider="anthropic"  # Valid value for the field
        )
        # Directly test with invalid provider string
        settings.llm_provider = "unsupported_provider"

        with pytest.raises(LLMConfigError) as exc_info:
            get_llm_client(settings)

        assert "Unsupported LLM provider" in str(exc_info.value)


class TestLLMExceptions:
    """Tests for LLM exception hierarchy"""

    def test_llm_error_base(self):
        """Test base LLMError exception"""
        error = LLMError("Base error")
        assert str(error) == "Base error"
        assert isinstance(error, Exception)

    def test_llm_config_error(self):
        """Test LLMConfigError exception"""
        error = LLMConfigError("Config error")
        assert str(error) == "Config error"
        assert isinstance(error, LLMError)
        assert isinstance(error, Exception)

    def test_llm_call_error(self):
        """Test LLMCallError exception"""
        error = LLMCallError("Call error")
        assert str(error) == "Call error"
        assert isinstance(error, LLMError)
        assert isinstance(error, Exception)
