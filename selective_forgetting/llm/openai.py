"""
OpenAI GPT LLM provider implementation.
"""

from typing import Optional

from selective_forgetting.llm.base import LLMClient, LLMConfigError, LLMCallError


class OpenAIClient(LLMClient):
    """OpenAI GPT LLM client."""

    def __init__(self, api_key: Optional[str], model: str, temperature: float = 0.0):
        super().__init__(model, temperature)
        if not api_key:
            raise LLMConfigError("LLM_API_KEY is required for OpenAI provider")

        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise LLMConfigError(
                "openai package not installed. Run: pip install openai"
            )

        self.client = AsyncOpenAI(api_key=api_key)

    async def generate(self, system: str, user: str) -> str:
        """Generate response using OpenAI API."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise LLMCallError(f"OpenAI API call failed: {e}")


class OpenAICompatibleClient(LLMClient):
    """Client for any OpenAI-compatible API."""

    def __init__(
        self,
        api_key: Optional[str],
        model: str,
        base_url: str,
        temperature: float = 0.0,
    ):
        super().__init__(model, temperature)
        if not base_url:
            raise LLMConfigError("LLM_BASE_URL is required for openai-compatible provider")

        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise LLMConfigError(
                "openai package not installed. Run: pip install openai"
            )

        self.client = AsyncOpenAI(
            api_key=api_key or "dummy",  # Some APIs don't require keys
            base_url=base_url,
        )

    async def generate(self, system: str, user: str) -> str:
        """Generate response using OpenAI-compatible API."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise LLMCallError(f"OpenAI-compatible API call failed: {e}")
