"""
Test fixtures for Selective Forgetting Engine tests.
"""

import time
from typing import Literal, Optional

import pytest

from selective_forgetting.core.config import Settings
from selective_forgetting.core.models import Memory, MemoryMetadata
from selective_forgetting.llm.base import LLMClient
from selective_forgetting.storage.chromadb import ChromaDBMemoryStore


class MockLLMClient(LLMClient):
    """
    Mock LLM client for testing that returns preset responses.
    """

    def __init__(self, model: str = "mock", temperature: float = 0.0):
        super().__init__(model, temperature)
        self.preset_responses = {}
        self.call_history = []

    def set_response(self, key: str, response: str):
        """Set a preset response for a specific query pattern."""
        self.preset_responses[key] = response

    async def generate(self, system: str, user: str) -> str:
        """Generate a mock response."""
        self.call_history.append({"system": system, "user": user})

        # Check for preset responses based on content
        for key, response in self.preset_responses.items():
            if key in user:
                return response

        # Default responses for common patterns
        if "London" in user and "Berlin" in user:
            return """{
                "relationship": "CONTRADICTION",
                "confidence": 0.95,
                "explanation": "First memory states living in London, second states moved to Berlin",
                "keep": "B"
            }"""

        if "coffee" in user and "tea" in user:
            return """{
                "relationship": "COMPATIBLE",
                "confidence": 0.9,
                "explanation": "Both preferences can coexist",
                "keep": "both"
            }"""

        # Check for duplicate (very similar content)
        lines = user.split("\n")
        if len(lines) >= 2:
            content_a = lines[0].split("): ", 1)[-1] if "): " in lines[0] else ""
            content_b = lines[1].split("): ", 1)[-1] if "): " in lines[1] else ""

            if content_a and content_b and content_a.lower() == content_b.lower():
                return """{
                    "relationship": "DUPLICATE",
                    "confidence": 0.99,
                    "explanation": "Identical content",
                    "keep": "A"
                }"""

        # Default: compatible
        return """{
            "relationship": "COMPATIBLE",
            "confidence": 0.8,
            "explanation": "No conflict detected",
            "keep": "both"
        }"""


@pytest.fixture
def test_settings():
    """Create test settings with in-memory ChromaDB."""
    return Settings(
        llm_provider="anthropic",
        llm_api_key="test-key",
        llm_model="claude-test",
        chroma_persist_dir=":memory:",  # In-memory ChromaDB
        decay_lambda_t=0.01,
        decay_lambda_a=0.3,
        decay_alpha=0.5,
        prune_threshold=0.15,
        prune_interval_hours=6,
        conflict_similarity_threshold=0.75,
        audit_window_days=30,
    )


@pytest.fixture
def memory_store(test_settings):
    """Create an in-memory memory store for testing."""
    # Use a unique collection name for each test
    collection_name = f"test_{int(time.time() * 1000000)}"
    store = ChromaDBMemoryStore(test_settings, collection_name=collection_name)

    yield store

    # Cleanup
    try:
        store.reset()
    except:
        pass


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    return MockLLMClient()


def make_memory(
    content: str,
    days_old: int = 0,
    access_count: int = 0,
    source: Literal["user_stated", "inferred", "system"] = "inferred",
    tags: Optional[list[str]] = None,
    confidence: Optional[float] = None,
) -> Memory:
    """
    Helper function to create a memory with specific age and access count.

    Args:
        content: Memory content
        days_old: How many days ago the memory was created
        access_count: Number of times accessed
        source: Memory source
        tags: Optional tags
        confidence: Optional confidence override

    Returns:
        A Memory object
    """
    memory = Memory.create(
        content=content,
        source=source,
        tags=tags,
        confidence=confidence,
    )

    # Set creation time
    if days_old > 0:
        memory.metadata.created_at = time.time() - (days_old * 86400)

    # Set access count
    memory.metadata.access_count = access_count

    return memory


def inject_memory(store: ChromaDBMemoryStore, memory: Memory) -> Memory:
    """
    Helper function to inject a memory into the store.

    Args:
        store: ChromaDBMemoryStore instance
        memory: Memory to inject

    Returns:
        The injected memory
    """
    store.add_memory(memory)
    return memory


# Export helper functions for use in tests
__all__ = [
    "test_settings",
    "memory_store",
    "mock_llm_client",
    "make_memory",
    "inject_memory",
    "MockLLMClient",
]
