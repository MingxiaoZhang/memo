"""
Anthropic Claude LLM provider implementation.
"""

from typing import Optional

from selective_forgetting.llm.base import LLMClient, LLMConfigError, LLMCallError


class AnthropicClient(LLMClient):
    """Anthropic Claude LLM client."""

    def __init__(self, api_key: Optional[str], model: str, temperature: float = 0.0):
        super().__init__(model, temperature)
        if not api_key:
            raise LLMConfigError("LLM_API_KEY is required for Anthropic provider")

        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise LLMConfigError(
                "anthropic package not installed. Run: pip install anthropic"
            )

        self.client = AsyncAnthropic(api_key=api_key)

    async def generate(self, system: str, user: str) -> str:
        """Generate response using Anthropic API."""
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                temperature=self.temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return response.content[0].text
        except Exception as e:
            raise LLMCallError(f"Anthropic API call failed: {e}")
