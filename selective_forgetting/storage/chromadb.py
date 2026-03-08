"""
ChromaDB vector database implementation.
"""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from selective_forgetting.core.config import Settings
from selective_forgetting.core.models import Memory, MemoryMetadata
from selective_forgetting.storage.base import MemoryStore as BaseMemoryStore

logger = logging.getLogger(__name__)


class ChromaDBMemoryStore(BaseMemoryStore):
    """
    ChromaDB implementation of the memory store.
    Manages memory embeddings and metadata using ChromaDB.
    """

    def __init__(self, settings: Settings, collection_name: str = "memories"):
        """
        Initialize the ChromaDB memory store.

        Args:
            settings: Application settings
            collection_name: Name of the ChromaDB collection
        """
        self.settings = settings
        self.collection_name = collection_name

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Selective Forgetting Engine memory store"},
        )

        logger.info(
            f"Initialized ChromaDBMemoryStore with collection '{collection_name}' "
            f"at {settings.chroma_persist_dir}"
        )

    def _prepare_metadata_for_chroma(self, metadata_dict: dict) -> dict:
        """Prepare metadata dict for ChromaDB by handling incompatible types."""
        # ChromaDB doesn't support nested lists - convert tags to comma-separated string
        metadata_dict["tags"] = ",".join(metadata_dict.get("tags", []))

        # ChromaDB doesn't support None values - replace with defaults
        metadata_dict["superseded_by"] = metadata_dict.get("superseded_by") or ""
        metadata_dict["deleted_at"] = metadata_dict.get("deleted_at") or 0.0

        return metadata_dict

    def add_memory(self, memory: Memory) -> None:
        """Add a new memory to the store."""
        metadata_dict = self._prepare_metadata_for_chroma(memory.metadata.model_dump())

        # Add to collection
        self.collection.add(
            ids=[memory.metadata.memory_id],
            documents=[memory.metadata.content],
            metadatas=[metadata_dict],
        )

        logger.debug(f"Added memory {memory.metadata.memory_id} to store")

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        result = self.collection.get(
            ids=[memory_id],
            include=["documents", "metadatas", "embeddings"],
        )

        if not result["ids"]:
            return None

        return self._parse_chroma_result(result, index=0)

    def update_memory(self, memory: Memory) -> None:
        """Update an existing memory's metadata."""
        metadata_dict = self._prepare_metadata_for_chroma(memory.metadata.model_dump())

        self.collection.update(
            ids=[memory.metadata.memory_id],
            metadatas=[metadata_dict],
        )

        logger.debug(f"Updated memory {memory.metadata.memory_id}")

    def delete_memory(self, memory_id: str) -> None:
        """Permanently delete a memory from the store."""
        self.collection.delete(ids=[memory_id])
        logger.debug(f"Deleted memory {memory_id}")

    def query_similar(
        self,
        query_text: str,
        top_k: int = 10,
        include_deleted: bool = False,
    ) -> list[tuple[Memory, float]]:
        """Find memories similar to a query text."""
        # Build where clause to filter deleted memories
        where = None if include_deleted else {"is_deleted": False}

        result = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "embeddings", "distances"],
        )

        # Parse results
        memories_with_scores = []
        if result["ids"] and result["ids"][0]:
            for i in range(len(result["ids"][0])):
                memory = self._parse_chroma_result(result, index=i, query_index=0)
                # ChromaDB returns distances, convert to similarity (1 - normalized_distance)
                # For cosine distance, similarity = 1 - distance
                distance = result["distances"][0][i]
                similarity = 1.0 - distance
                memories_with_scores.append((memory, similarity))

        return memories_with_scores

    def get_all_memories(
        self,
        include_deleted: bool = False,
        limit: Optional[int] = None,
    ) -> list[Memory]:
        """Retrieve all memories from the store."""
        where = None if include_deleted else {"is_deleted": False}

        result = self.collection.get(
            where=where,
            limit=limit,
            include=["documents", "metadatas", "embeddings"],
        )

        memories = []
        if result["ids"]:
            for i in range(len(result["ids"])):
                memory = self._parse_chroma_result(result, index=i)
                memories.append(memory)

        return memories

    def count_memories(self, include_deleted: bool = False) -> int:
        """Count the number of memories in the store."""
        where = None if include_deleted else {"is_deleted": False}
        result = self.collection.get(where=where, include=[])
        return len(result["ids"])

    def _parse_chroma_result(
        self,
        result: dict,
        index: int,
        query_index: Optional[int] = None,
    ) -> Memory:
        """
        Parse a ChromaDB result into a Memory object.

        Args:
            result: ChromaDB query/get result
            index: Index within the result list
            query_index: Index for query results (when multiple queries)

        Returns:
            A Memory object
        """
        if query_index is not None:
            # Query result (nested list)
            memory_id = result["ids"][query_index][index]
            document = result["documents"][query_index][index]
            metadata_dict = result["metadatas"][query_index][index]
            embedding = result.get("embeddings", [[None]])[query_index][index]
        else:
            # Get result (flat list)
            memory_id = result["ids"][index]
            document = result["documents"][index]
            metadata_dict = result["metadatas"][index]
            embedding = result.get("embeddings", [None])[index]

        # Convert tags back from string to list
        if "tags" in metadata_dict and isinstance(metadata_dict["tags"], str):
            metadata_dict["tags"] = (
                [tag.strip() for tag in metadata_dict["tags"].split(",")]
                if metadata_dict["tags"]
                else []
            )

        # Convert ChromaDB defaults back to None
        metadata_dict["superseded_by"] = metadata_dict.get("superseded_by") or None
        if metadata_dict.get("deleted_at") == 0.0:
            metadata_dict["deleted_at"] = None

        # Reconstruct MemoryMetadata
        metadata = MemoryMetadata(**metadata_dict)

        return Memory(metadata=metadata, embedding=embedding)

    def reset(self) -> None:
        """Delete all memories and reset the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Selective Forgetting Engine memory store"},
        )
        logger.warning(f"Reset collection '{self.collection_name}'")
