"""
Agent wrapper for transparent memory operations with decay scoring.
This is the main API that application code should use.
"""

import logging
from typing import Literal, Optional

from selective_forgetting.core.config import Settings, settings as default_settings
from selective_forgetting.core.models import Memory
from selective_forgetting.detection.conflict import ConflictDetector
from selective_forgetting.llm.factory import get_llm_client
from selective_forgetting.scoring.decay import calculate_combined_rank, update_decay_score
from selective_forgetting.storage.chromadb import ChromaDBMemoryStore

logger = logging.getLogger(__name__)


class SelectiveForgettingAgent:
    """
    Main agent interface for memory operations.
    Handles remembering and recalling with automatic decay scoring and conflict detection.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        collection_name: str = "memories",
    ):
        """
        Initialize the agent.

        Args:
            settings: Application settings (uses default if not provided)
            collection_name: ChromaDB collection name
        """
        self.settings = settings or default_settings
        self.store = ChromaDBMemoryStore(self.settings, collection_name=collection_name)

        # Initialize LLM client and conflict detector
        llm_client = get_llm_client(self.settings)
        self.conflict_detector = ConflictDetector(
            store=self.store,
            settings=self.settings,
            llm_client=llm_client,
        )

        logger.info("Initialized SelectiveForgettingAgent")

    async def remember(
        self,
        content: str,
        source: Literal["user_stated", "inferred", "system"] = "inferred",
        tags: Optional[list[str]] = None,
        confidence: Optional[float] = None,
    ) -> str:
        """
        Store a new memory with automatic conflict detection.

        This method:
        1. Creates a new memory with metadata
        2. Checks for conflicts with existing memories
        3. Resolves any conflicts found
        4. Stores the memory

        Args:
            content: The text content to remember
            source: Origin of this memory
            tags: Optional categorical tags
            confidence: Optional confidence override

        Returns:
            The memory_id of the stored memory

        Example:
            >>> agent = SelectiveForgettingAgent()
            >>> memory_id = await agent.remember(
            ...     "I prefer dark mode",
            ...     source="user_stated",
            ...     tags=["preference", "ui"]
            ... )
        """
        # Create the memory
        memory = Memory.create(
            content=content,
            source=source,
            tags=tags,
            confidence=confidence,
        )

        logger.info(f"Remembering: {content[:50]}...")

        # Check for conflicts with existing memories
        conflicts = await self.conflict_detector.find_conflicts_for_memory(
            memory=memory,
            top_k=10,
        )

        # Resolve conflicts before storing
        for existing_memory, classification in conflicts:
            logger.info(
                f"Conflict detected: {classification.relationship} "
                f"with {existing_memory.metadata.memory_id[:8]}"
            )
            await self.conflict_detector.resolve_conflict(
                memory_a=memory,
                memory_b=existing_memory,
                classification=classification,
            )

        # Store the memory
        self.store.add_memory(memory)

        logger.info(f"Stored memory {memory.metadata.memory_id}")
        return memory.metadata.memory_id

    async def recall(
        self,
        query: str,
        top_k: int = 5,
        min_decay_score: float = 0.2,
    ) -> list[Memory]:
        """
        Retrieve memories similar to a query, ranked by relevance and freshness.

        This method:
        1. Finds similar memories using vector search
        2. Filters out low-decay memories
        3. Re-ranks by (similarity * decay_score)
        4. Updates access metadata for returned memories

        Args:
            query: The text to search for
            top_k: Number of memories to return
            min_decay_score: Minimum decay score threshold

        Returns:
            List of Memory objects, sorted by combined rank descending

        Example:
            >>> agent = SelectiveForgettingAgent()
            >>> memories = await agent.recall("user preferences", top_k=5)
            >>> for memory in memories:
            ...     print(f"{memory.metadata.content} (score: {memory.metadata.decay_score:.2f})")
        """
        logger.debug(f"Recalling: {query[:50]}...")

        # Retrieve more candidates than needed (for filtering)
        candidate_count = top_k * 3
        similar_memories = self.store.query_similar(
            query_text=query,
            top_k=candidate_count,
            include_deleted=False,
        )

        # Filter and re-rank
        ranked_memories = []
        for memory, similarity in similar_memories:
            # Skip memories below decay threshold
            if memory.metadata.decay_score < min_decay_score:
                continue

            # Calculate combined rank
            rank = calculate_combined_rank(similarity, memory.metadata.decay_score)
            ranked_memories.append((memory, rank))

        # Sort by combined rank descending
        ranked_memories.sort(key=lambda x: x[1], reverse=True)

        # Take top_k and update access metadata
        result_memories = []
        for memory, rank in ranked_memories[:top_k]:
            # Update access tracking
            memory.metadata.mark_accessed()

            # Recalculate decay score (access count just increased)
            update_decay_score(memory.metadata, self.settings)

            # Update in store
            self.store.update_memory(memory)

            result_memories.append(memory)

        logger.debug(f"Recalled {len(result_memories)} memories")
        return result_memories

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """
        Retrieve a specific memory by ID.

        Args:
            memory_id: The memory ID

        Returns:
            The memory if found, None otherwise
        """
        return self.store.get_memory(memory_id)

    def get_all_memories(
        self,
        include_deleted: bool = False,
        min_decay_score: Optional[float] = None,
    ) -> list[Memory]:
        """
        Retrieve all memories from the store.

        Args:
            include_deleted: Whether to include soft-deleted memories
            min_decay_score: Optional minimum decay score filter

        Returns:
            List of all matching memories
        """
        memories = self.store.get_all_memories(include_deleted=include_deleted)

        if min_decay_score is not None:
            memories = [
                m for m in memories
                if m.metadata.decay_score >= min_decay_score
            ]

        return memories

    def count_memories(self, include_deleted: bool = False) -> int:
        """
        Count the number of memories in the store.

        Args:
            include_deleted: Whether to include soft-deleted memories

        Returns:
            Number of memories
        """
        return self.store.count_memories(include_deleted=include_deleted)

    def reset(self) -> None:
        """
        Delete all memories and reset the store.
        WARNING: This is destructive and cannot be undone.
        """
        logger.warning("Resetting all memories!")
        self.store.reset()
