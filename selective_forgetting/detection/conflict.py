"""
Conflict detection module for identifying contradictions between memories.
Uses LLM-powered semantic analysis to classify memory relationships.
"""

import json
import logging
from datetime import datetime
from typing import Optional

from pydantic import ValidationError

from selective_forgetting.core.config import Settings
from selective_forgetting.core.models import ConflictClassification, Memory
from selective_forgetting.llm.base import LLMClient, LLMCallError
from selective_forgetting.llm.factory import get_llm_client
from selective_forgetting.storage.base import MemoryStore

logger = logging.getLogger(__name__)


class ConflictResolutionError(Exception):
    """Error during conflict resolution (e.g., circular supersession)."""
    pass


class ConflictDetector:
    """
    Detects and resolves conflicts between memories using LLM analysis.
    """

    def __init__(self, store: MemoryStore, settings: Settings, llm_client: Optional[LLMClient] = None):
        """
        Initialize the conflict detector.

        Args:
            store: Memory store instance
            settings: Application settings
            llm_client: Optional LLM client (will create one if not provided)
        """
        self.store = store
        self.settings = settings
        self.llm_client = llm_client or get_llm_client(settings)

    async def check_conflict(
        self,
        memory_a: Memory,
        memory_b: Memory,
    ) -> Optional[ConflictClassification]:
        """
        Check if two memories conflict using LLM analysis.

        Args:
            memory_a: First memory
            memory_b: Second memory

        Returns:
            ConflictClassification if analysis succeeds, None if it fails
        """
        # Format dates for the prompt
        date_a = datetime.fromtimestamp(memory_a.metadata.created_at).strftime("%Y-%m-%d")
        date_b = datetime.fromtimestamp(memory_b.metadata.created_at).strftime("%Y-%m-%d")

        system_prompt = """You are a memory conflict detector. Given two memory statements,
classify their relationship as one of:
- CONTRADICTION: The memories directly contradict each other
- SUPERSESSION: One memory updates or replaces the other
- DUPLICATE: The memories say essentially the same thing
- COMPATIBLE: The memories can coexist without conflict

Respond in valid JSON format with this exact structure:
{
  "relationship": "CONTRADICTION|SUPERSESSION|DUPLICATE|COMPATIBLE",
  "confidence": 0.0-1.0,
  "explanation": "brief explanation",
  "keep": "A|B|both"
}"""

        user_prompt = f"""Memory A (created {date_a}): {memory_a.metadata.content}
Memory B (created {date_b}): {memory_b.metadata.content}

Analyze the relationship between these memories."""

        try:
            # Call LLM with retry logic
            response = await self.llm_client.generate_with_retry(
                system=system_prompt,
                user=user_prompt,
                max_retries=3,
            )

            # Parse JSON response
            classification = self._parse_llm_response(response)

            if classification:
                logger.debug(
                    f"Conflict check: {memory_a.metadata.memory_id[:8]} vs "
                    f"{memory_b.metadata.memory_id[:8]} -> {classification.relationship}"
                )

            return classification

        except LLMCallError as e:
            logger.warning(f"LLM conflict check failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in conflict check: {e}")
            return None

    def _parse_llm_response(self, response: str) -> Optional[ConflictClassification]:
        """
        Parse LLM JSON response into ConflictClassification.

        Args:
            response: Raw LLM response

        Returns:
            ConflictClassification if parsing succeeds, None otherwise
        """
        try:
            # Extract JSON from response (handle markdown code blocks)
            response = response.strip()
            if response.startswith("```"):
                # Remove markdown code block markers
                lines = response.split("\n")
                response = "\n".join(lines[1:-1]) if len(lines) > 2 else response

            # Parse JSON
            data = json.loads(response)
            return ConflictClassification(**data)

        except (json.JSONDecodeError, ValidationError) as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            logger.debug(f"Raw response: {response}")
            return None

    async def find_conflicts_for_memory(
        self,
        memory: Memory,
        top_k: int = 10,
    ) -> list[tuple[Memory, ConflictClassification]]:
        """
        Find conflicts between a new memory and existing memories.

        This is called at ingest time before storing a new memory.

        Args:
            memory: The new memory to check
            top_k: Number of similar memories to check

        Returns:
            List of (existing_memory, classification) tuples for detected conflicts
        """
        conflicts = []

        # Find similar memories
        similar_memories = self.store.query_similar(
            query_text=memory.metadata.content,
            top_k=top_k,
            include_deleted=False,
        )

        # Check each candidate above similarity threshold
        for existing_memory, similarity in similar_memories:
            # Skip if below similarity threshold
            if similarity < self.settings.conflict_similarity_threshold:
                continue

            # Don't check against itself
            if existing_memory.metadata.memory_id == memory.metadata.memory_id:
                continue

            # Run LLM conflict check
            classification = await self.check_conflict(memory, existing_memory)

            if classification and classification.relationship != "COMPATIBLE":
                conflicts.append((existing_memory, classification))

                # Early exit optimization: For DUPLICATE/SUPERSESSION,
                # no need to check more - we'll resolve this one
                if classification.relationship in ("DUPLICATE", "SUPERSESSION"):
                    logger.debug(f"Early exit: {classification.relationship} found, skipping remaining checks")
                    break

        return conflicts

    async def resolve_conflict(
        self,
        memory_a: Memory,
        memory_b: Memory,
        classification: ConflictClassification,
    ) -> None:
        """
        Resolve a detected conflict by updating memory metadata.

        Resolution actions:
        - CONTRADICTION/SUPERSESSION: Mark older memory as superseded
        - DUPLICATE: Keep higher confidence, soft-delete the other
        - COMPATIBLE: No action

        Args:
            memory_a: First memory
            memory_b: Second memory
            classification: The conflict classification

        Raises:
            ConflictResolutionError: If circular supersession detected
        """
        relationship = classification.relationship

        if relationship == "COMPATIBLE":
            # No action needed
            return

        # Determine which is older
        if memory_a.metadata.created_at < memory_b.metadata.created_at:
            older, newer = memory_a, memory_b
        else:
            older, newer = memory_b, memory_a

        if relationship in ("CONTRADICTION", "SUPERSESSION"):
            # Check for circular supersession
            if newer.metadata.superseded_by == older.metadata.memory_id:
                raise ConflictResolutionError(
                    f"Circular supersession detected: "
                    f"{older.metadata.memory_id} <-> {newer.metadata.memory_id}"
                )

            # Mark older memory as superseded
            older.metadata.supersede(newer.metadata.memory_id)
            self.store.update_memory(older)

            logger.info(
                f"Resolved {relationship}: {older.metadata.memory_id[:8]} "
                f"superseded by {newer.metadata.memory_id[:8]}"
            )

        elif relationship == "DUPLICATE":
            # Keep the one with higher confidence
            if memory_a.metadata.confidence >= memory_b.metadata.confidence:
                to_delete = memory_b
                to_keep = memory_a
            else:
                to_delete = memory_a
                to_keep = memory_b

            # Soft-delete the duplicate
            to_delete.metadata.mark_deleted()
            self.store.update_memory(to_delete)

            logger.info(
                f"Resolved DUPLICATE: deleted {to_delete.metadata.memory_id[:8]}, "
                f"kept {to_keep.metadata.memory_id[:8]}"
            )

    async def scan_all_conflicts(
        self,
        min_decay_score: float = 0.3,
    ) -> list[tuple[Memory, Memory, ConflictClassification]]:
        """
        Scan all memories for conflicts.

        This is called during prune cycles to find new conflicts that
        may have emerged between existing memories.

        Args:
            min_decay_score: Only check memories above this threshold

        Returns:
            List of (memory_a, memory_b, classification) tuples
        """
        conflicts = []

        # Get all non-deleted memories above threshold
        all_memories = [
            m for m in self.store.get_all_memories(include_deleted=False)
            if m.metadata.decay_score >= min_decay_score
        ]

        logger.info(f"Scanning {len(all_memories)} memories for conflicts...")

        # Check each pair
        checked_pairs = set()
        for i, memory_a in enumerate(all_memories):
            # Find similar memories to this one
            similar_memories = self.store.query_similar(
                query_text=memory_a.metadata.content,
                top_k=10,
                include_deleted=False,
            )

            for memory_b, similarity in similar_memories:
                # Skip if below threshold
                if similarity < self.settings.conflict_similarity_threshold:
                    continue

                # Skip self
                if memory_a.metadata.memory_id == memory_b.metadata.memory_id:
                    continue

                # Skip if already checked (order doesn't matter)
                pair_id = tuple(sorted([
                    memory_a.metadata.memory_id,
                    memory_b.metadata.memory_id
                ]))
                if pair_id in checked_pairs:
                    continue
                checked_pairs.add(pair_id)

                # Run conflict check
                classification = await self.check_conflict(memory_a, memory_b)

                if classification and classification.relationship != "COMPATIBLE":
                    conflicts.append((memory_a, memory_b, classification))

        logger.info(f"Found {len(conflicts)} conflicts")
        return conflicts
