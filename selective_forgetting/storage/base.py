"""
Abstract base class for memory storage backends.
"""

from abc import ABC, abstractmethod
from typing import Optional

from selective_forgetting.core.models import Memory


class MemoryStore(ABC):
    """Abstract interface for memory storage backends."""

    @abstractmethod
    def add_memory(self, memory: Memory) -> None:
        """
        Add a new memory to the store.

        Args:
            memory: The memory to store

        Raises:
            ValueError: If the memory already exists
        """
        pass

    @abstractmethod
    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """
        Retrieve a memory by ID.

        Args:
            memory_id: The memory ID to retrieve

        Returns:
            The memory if found, None otherwise
        """
        pass

    @abstractmethod
    def update_memory(self, memory: Memory) -> None:
        """
        Update an existing memory's metadata.

        Args:
            memory: The memory with updated metadata

        Raises:
            ValueError: If the memory doesn't exist
        """
        pass

    @abstractmethod
    def delete_memory(self, memory_id: str) -> None:
        """
        Permanently delete a memory from the store.

        Args:
            memory_id: The memory ID to delete
        """
        pass

    @abstractmethod
    def query_similar(
        self,
        query_text: str,
        top_k: int = 10,
        include_deleted: bool = False,
    ) -> list[tuple[Memory, float]]:
        """
        Find memories similar to a query text.

        Args:
            query_text: Text to search for
            top_k: Number of results to return
            include_deleted: Whether to include soft-deleted memories

        Returns:
            List of (Memory, similarity_score) tuples, sorted by similarity descending
        """
        pass

    @abstractmethod
    def get_all_memories(
        self,
        include_deleted: bool = False,
        limit: Optional[int] = None,
    ) -> list[Memory]:
        """
        Retrieve all memories from the store.

        Args:
            include_deleted: Whether to include soft-deleted memories
            limit: Maximum number of memories to return

        Returns:
            List of all memories
        """
        pass

    @abstractmethod
    def count_memories(self, include_deleted: bool = False) -> int:
        """
        Count the number of memories in the store.

        Args:
            include_deleted: Whether to include soft-deleted memories

        Returns:
            Number of memories
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """
        Delete all memories and reset the store.
        WARNING: This is destructive and cannot be undone.
        """
        pass
