"""
Groq LLM client implementation.

Groq provides fast inference with a generous free tier:
- Free tier: 14,400 requests/day (10 req/min)
- Models: llama-3.3-70b, llama-3.1-8b, mixtral-8x7b, gemma-7b
- API compatible with OpenAI format
"""

import logging
from typing import Optional

from openai import AsyncOpenAI

from selective_forgetting.llm.base import LLMClient

logger = logging.getLogger(__name__)


class GroqClient(LLMClient):
    """
    Groq LLM client using OpenAI-compatible API.

    Groq provides fast inference with free tier access.
    Free tier limits: 14,400 requests/day, 10 requests/minute.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.0,
        max_retries: int = 3,
    ):
        """
        Initialize Groq client.

        Args:
            api_key: Groq API key (get free at https://console.groq.com)
            model: Model name (default: llama-3.3-70b-versatile)
            temperature: Sampling temperature
            max_retries: Maximum number of retry attempts
        """
        super().__init__(max_retries=max_retries)
        self.model = model
        self.temperature = temperature

        # Use OpenAI SDK with Groq base URL
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

        logger.info(f"Initialized GroqClient with model {model}")

    async def _call_api(self, system: str, user: str) -> str:
        """Call Groq API using OpenAI-compatible format."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
        )

        return response.choices[0].message.content
