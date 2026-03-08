"""
Ollama local LLM provider implementation.
"""

import httpx

from selective_forgetting.llm.base import LLMClient, LLMCallError


class OllamaClient(LLMClient):
    """Ollama local LLM client."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        base_url: str = "http://localhost:11434",
    ):
        super().__init__(model, temperature)
        self.base_url = base_url.rstrip("/")

    async def generate(self, system: str, user: str) -> str:
        """Generate response using Ollama API."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")
        except httpx.TimeoutException:
            raise LLMCallError("Ollama request timed out")
        except httpx.HTTPStatusError as e:
            raise LLMCallError(f"Ollama API error: {e.response.status_code}")
        except Exception as e:
            raise LLMCallError(f"Ollama API call failed: {e}")
