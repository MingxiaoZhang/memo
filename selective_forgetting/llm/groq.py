"""
Groq LLM client implementation.

Groq provides fast inference with a generous free tier:
- Free tier: 14,400 requests/day (10 req/min)
- Models: llama-3.3-70b, llama-3.1-8b, mixtral-8x7b, gemma-7b
- API compatible with OpenAI format
"""

from typing import Optional

from selective_forgetting.llm.base import LLMClient, LLMConfigError, LLMCallError


class GroqClient(LLMClient):
    """
    Groq LLM client using OpenAI-compatible API.

    Groq provides fast inference with free tier access.
    Free tier limits: 14,400 requests/day, 10 requests/minute.
    """

    def __init__(
        self,
        api_key: Optional[str],
        model: str,
        temperature: float = 0.0,
    ):
        """
        Initialize Groq client.

        Args:
            api_key: Groq API key (get free at https://console.groq.com)
            model: Model name (e.g., llama-3.3-70b-versatile)
            temperature: Sampling temperature
        """
        super().__init__(model, temperature)
        if not api_key:
            raise LLMConfigError("LLM_API_KEY is required for Groq provider")

        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise LLMConfigError(
                "openai package not installed. Run: pip install openai"
            )

        # Use OpenAI SDK with Groq base URL
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    async def generate(self, system: str, user: str) -> str:
        """Generate response using Groq API."""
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
            raise LLMCallError(f"Groq API call failed: {e}")
