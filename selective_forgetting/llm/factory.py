"""
Factory for creating LLM clients based on configuration.
"""

from selective_forgetting.core.config import Settings
from selective_forgetting.llm.base import LLMClient, LLMConfigError
from selective_forgetting.llm.anthropic import AnthropicClient
from selective_forgetting.llm.openai import OpenAIClient, OpenAICompatibleClient
from selective_forgetting.llm.ollama import OllamaClient
from selective_forgetting.llm.groq import GroqClient


def get_llm_client(settings: Settings) -> LLMClient:
    """
    Factory function to get the appropriate LLM client based on settings.

    Args:
        settings: Application settings

    Returns:
        An LLM client instance

    Raises:
        LLMConfigError: If the provider is not supported or configuration is invalid
    """
    provider = settings.llm_provider
    model = settings.llm_model
    temperature = settings.llm_temperature

    if provider == "anthropic":
        return AnthropicClient(
            api_key=settings.llm_api_key,
            model=model,
            temperature=temperature,
        )
    elif provider == "openai":
        return OpenAIClient(
            api_key=settings.llm_api_key,
            model=model,
            temperature=temperature,
        )
    elif provider == "ollama":
        base_url = settings.llm_base_url or "http://localhost:11434"
        return OllamaClient(
            model=model,
            temperature=temperature,
            base_url=base_url,
        )
    elif provider == "groq":
        return GroqClient(
            api_key=settings.llm_api_key,
            model=model,
            temperature=temperature,
        )
    elif provider == "openai-compatible":
        if not settings.llm_base_url:
            raise LLMConfigError(
                "LLM_BASE_URL must be set for openai-compatible provider"
            )
        return OpenAICompatibleClient(
            api_key=settings.llm_api_key,
            model=model,
            base_url=settings.llm_base_url,
            temperature=temperature,
        )
    else:
        raise LLMConfigError(
            f"Unsupported LLM provider: {provider}. "
            f"Supported: anthropic, openai, ollama, groq, openai-compatible"
        )
