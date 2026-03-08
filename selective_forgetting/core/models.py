"""
Data models for the Selective Forgetting Engine.
Defines the Memory and MemoryMetadata structures.
"""

import time
import uuid
from typing import Literal, Optional
from pydantic import BaseModel, Field


class MemoryMetadata(BaseModel):
    """
    Metadata schema for each memory stored in the vector DB.
    Tracks decay, access patterns, and conflict resolution state.
    """

    memory_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this memory"
    )

    content: str = Field(
        ...,
        description="Raw text of the memory"
    )

    created_at: float = Field(
        default_factory=time.time,
        description="Unix timestamp of creation"
    )

    last_accessed_at: float = Field(
        default_factory=time.time,
        description="Unix timestamp of last retrieval"
    )

    access_count: int = Field(
        default=0,
        description="Number of times this memory has been retrieved",
        ge=0
    )

    decay_score: float = Field(
        default=1.0,
        description="Current decay score (0.0 = dead, 1.0 = fully alive)",
        ge=0.0,
        le=1.0
    )

    source: Literal["user_stated", "inferred", "system"] = Field(
        default="inferred",
        description="Origin of this memory"
    )

    confidence: float = Field(
        default=0.6,
        description="Initial confidence in this memory",
        ge=0.0,
        le=1.0
    )

    superseded_by: Optional[str] = Field(
        default=None,
        description="ID of newer memory that contradicts this one"
    )

    tags: list[str] = Field(
        default_factory=list,
        description="Categorical tags for this memory"
    )

    is_deleted: bool = Field(
        default=False,
        description="Soft-delete flag for audit trail"
    )

    deleted_at: Optional[float] = Field(
        default=None,
        description="Unix timestamp when soft-deleted"
    )

    def mark_accessed(self) -> None:
        """Update access tracking metadata."""
        self.last_accessed_at = time.time()
        # Cap access_count at 10000 to prevent overflow
        if self.access_count < 10000:
            self.access_count += 1

    def mark_deleted(self) -> None:
        """Soft-delete this memory."""
        self.is_deleted = True
        self.deleted_at = time.time()

    def supersede(self, newer_memory_id: str) -> None:
        """Mark this memory as superseded by a newer one."""
        self.superseded_by = newer_memory_id
        self.decay_score = 0.1  # Force low score but keep for audit


class Memory(BaseModel):
    """
    A complete memory entry with metadata and vector embedding.
    This is the primary data structure used throughout the system.
    """

    metadata: MemoryMetadata
    embedding: Optional[list[float]] = Field(
        default=None,
        description="Vector embedding of the content"
    )

    @classmethod
    def create(
        cls,
        content: str,
        source: Literal["user_stated", "inferred", "system"] = "inferred",
        tags: Optional[list[str]] = None,
        confidence: Optional[float] = None,
    ) -> "Memory":
        """
        Factory method to create a new memory with appropriate defaults.

        Args:
            content: The text content of the memory
            source: Origin of the memory
            tags: Optional categorical tags
            confidence: Optional confidence override (uses source-based default if None)

        Returns:
            A new Memory instance
        """
        # Set confidence based on source if not provided
        if confidence is None:
            confidence_map = {
                "user_stated": 0.95,
                "inferred": 0.6,
                "system": 1.0,
            }
            confidence = confidence_map[source]

        metadata = MemoryMetadata(
            content=content,
            source=source,
            tags=tags or [],
            confidence=confidence,
        )

        return cls(metadata=metadata)


class ConflictClassification(BaseModel):
    """
    LLM response structure for conflict detection.
    Used to parse structured output from the LLM.
    """

    relationship: Literal["CONTRADICTION", "SUPERSESSION", "DUPLICATE", "COMPATIBLE"] = Field(
        ...,
        description="Type of relationship between two memories"
    )

    confidence: float = Field(
        ...,
        description="LLM's confidence in this classification",
        ge=0.0,
        le=1.0
    )

    explanation: str = Field(
        ...,
        description="Human-readable explanation of the relationship"
    )

    keep: Literal["A", "B", "both"] = Field(
        ...,
        description="Which memory to keep"
    )


class PruneReport(BaseModel):
    """
    Summary report generated after each prune cycle.
    Stored as JSON for audit trail.
    """

    cycle_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this prune cycle"
    )

    started_at: float = Field(
        default_factory=time.time,
        description="Unix timestamp when cycle started"
    )

    duration_seconds: float = Field(
        ...,
        description="How long the cycle took"
    )

    memories_scanned: int = Field(
        ...,
        description="Total number of memories examined",
        ge=0
    )

    scores_updated: int = Field(
        ...,
        description="Number of decay scores recalculated",
        ge=0
    )

    conflicts_found: int = Field(
        ...,
        description="Number of conflicts detected",
        ge=0
    )

    memories_pruned: int = Field(
        ...,
        description="Number of memories deleted or soft-deleted",
        ge=0
    )

    memories_flagged_for_review: int = Field(
        ...,
        description="Number of memories flagged for human review",
        ge=0
    )
