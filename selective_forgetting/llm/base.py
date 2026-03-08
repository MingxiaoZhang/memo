"""
Base LLM client interface and common utilities.
"""

import asyncio
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base exception for LLM-related errors."""
    pass


class LLMConfigError(LLMError):
    """Configuration error (e.g., missing API key)."""
    pass


class LLMCallError(LLMError):
    """Error during LLM API call (e.g., network timeout, rate limit)."""
    pass


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, model: str, temperature: float = 0.0):
        self.model = model
        self.temperature = temperature

    @abstractmethod
    async def generate(self, system: str, user: str) -> str:
        """
        Generate a response from the LLM.

        Args:
            system: System prompt
            user: User prompt

        Returns:
            LLM response as a string

        Raises:
            LLMConfigError: If configuration is invalid
            LLMCallError: If the API call fails
        """
        pass

    async def generate_with_retry(
        self,
        system: str,
        user: str,
        max_retries: int = 3,
    ) -> str:
        """
        Generate with exponential backoff retry logic.

        Args:
            system: System prompt
            user: User prompt
            max_retries: Maximum number of retry attempts

        Returns:
            LLM response as a string

        Raises:
            LLMCallError: If all retries fail
        """
        for attempt in range(max_retries):
            try:
                return await self.generate(system, user)
            except LLMCallError as e:
                if attempt == max_retries - 1:
                    raise
                # Exponential backoff: 1s, 2s, 4s
                wait_time = 2 ** attempt
                logger.warning(
                    f"LLM call failed (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)

        raise LLMCallError("All retry attempts failed")
