"""
Unit tests for ChromaDB storage backend.
"""

import pytest
from selective_forgetting.core.config import Settings
from selective_forgetting.core.models import Memory
from selective_forgetting.storage.chromadb import ChromaDBMemoryStore


@pytest.fixture
def test_settings(tmp_path):
    """Create test settings with temporary ChromaDB directory"""
    return Settings(
        chroma_persist_dir=str(tmp_path / "test_chroma"),
        llm_provider="anthropic"
    )


@pytest.fixture
def store(test_settings):
    """Create a ChromaDB store for testing"""
    store = ChromaDBMemoryStore(test_settings, collection_name="test_memories")
    yield store
    # Cleanup
    try:
        store.reset()
    except Exception:
        pass


@pytest.fixture
def sample_memory():
    """Create a sample memory for testing"""
    return Memory.create(
        content="User prefers Python over JavaScript",
        source="user_stated",
        confidence=0.9,
        tags=["preference", "programming"]
    )


class TestChromaDBMemoryStore:
    """Tests for ChromaDBMemoryStore"""

    def test_initialization(self, test_settings):
        """Test that store initializes correctly"""
        store = ChromaDBMemoryStore(test_settings, collection_name="test_init")
        assert store.collection_name == "test_init"
        assert store.settings == test_settings
        assert store.client is not None
        assert store.collection is not None

    def test_add_memory(self, store, sample_memory):
        """Test adding a memory to the store"""
        store.add_memory(sample_memory)

        # Verify it was added
        retrieved = store.get_memory(sample_memory.metadata.memory_id)
        assert retrieved is not None
        assert retrieved.metadata.content == sample_memory.metadata.content
        assert retrieved.metadata.memory_id == sample_memory.metadata.memory_id

    def test_get_memory_not_found(self, store):
        """Test getting a non-existent memory returns None"""
        result = store.get_memory("non-existent-id")
        assert result is None

    def test_update_memory(self, store, sample_memory):
        """Test updating an existing memory"""
        # Add memory
        store.add_memory(sample_memory)

        # Update metadata
        sample_memory.metadata.decay_score = 0.5
        sample_memory.metadata.access_count = 5
        store.update_memory(sample_memory)

        # Verify update
        retrieved = store.get_memory(sample_memory.metadata.memory_id)
        assert retrieved.metadata.decay_score == 0.5
        assert retrieved.metadata.access_count == 5

    def test_delete_memory(self, store, sample_memory):
        """Test permanently deleting a memory"""
        # Add memory
        store.add_memory(sample_memory)
        assert store.count_memories() == 1

        # Delete it
        store.delete_memory(sample_memory.metadata.memory_id)

        # Verify it's gone
        assert store.count_memories() == 0
        assert store.get_memory(sample_memory.metadata.memory_id) is None

    def test_count_memories(self, store):
        """Test counting memories"""
        assert store.count_memories() == 0

        # Add memories
        mem1 = Memory.create(content="Memory 1")
        mem2 = Memory.create(content="Memory 2")
        store.add_memory(mem1)
        store.add_memory(mem2)

        assert store.count_memories() == 2

    def test_count_memories_with_deleted(self, store):
        """Test counting memories including soft-deleted ones"""
        # Add memories
        mem1 = Memory.create(content="Memory 1")
        mem2 = Memory.create(content="Memory 2")
        store.add_memory(mem1)
        store.add_memory(mem2)

        # Soft-delete one
        mem1.metadata.mark_deleted()
        store.update_memory(mem1)

        # Count without deleted
        assert store.count_memories(include_deleted=False) == 1

        # Count with deleted
        assert store.count_memories(include_deleted=True) == 2

    def test_get_all_memories(self, store):
        """Test retrieving all memories"""
        # Add memories
        mem1 = Memory.create(content="Memory 1")
        mem2 = Memory.create(content="Memory 2")
        mem3 = Memory.create(content="Memory 3")
        store.add_memory(mem1)
        store.add_memory(mem2)
        store.add_memory(mem3)

        # Retrieve all
        all_memories = store.get_all_memories()
        assert len(all_memories) == 3

        contents = {m.metadata.content for m in all_memories}
        assert contents == {"Memory 1", "Memory 2", "Memory 3"}

    def test_get_all_memories_with_limit(self, store):
        """Test retrieving memories with a limit"""
        # Add memories
        for i in range(5):
            mem = Memory.create(content=f"Memory {i}")
            store.add_memory(mem)

        # Retrieve with limit
        limited = store.get_all_memories(limit=3)
        assert len(limited) == 3

    def test_get_all_memories_exclude_deleted(self, store):
        """Test that get_all_memories excludes soft-deleted by default"""
        # Add memories
        mem1 = Memory.create(content="Memory 1")
        mem2 = Memory.create(content="Memory 2")
        store.add_memory(mem1)
        store.add_memory(mem2)

        # Soft-delete one
        mem1.metadata.mark_deleted()
        store.update_memory(mem1)

        # Get without deleted
        active = store.get_all_memories(include_deleted=False)
        assert len(active) == 1
        assert active[0].metadata.content == "Memory 2"

        # Get with deleted
        all_memories = store.get_all_memories(include_deleted=True)
        assert len(all_memories) == 2

    def test_query_similar(self, store):
        """Test querying for similar memories"""
        # Add diverse memories
        mem1 = Memory.create(content="I love programming in Python")
        mem2 = Memory.create(content="Python is my favorite language")
        mem3 = Memory.create(content="I enjoy cooking Italian food")
        store.add_memory(mem1)
        store.add_memory(mem2)
        store.add_memory(mem3)

        # Query for Python-related memories
        results = store.query_similar("programming with Python", top_k=3)

        # Should return all 3, but Python-related ones should be more similar
        assert len(results) <= 3
        assert all(isinstance(r[0], Memory) for r in results)
        assert all(isinstance(r[1], float) for r in results)

        # Results should be sorted by similarity (descending)
        if len(results) > 1:
            similarities = [r[1] for r in results]
            assert similarities == sorted(similarities, reverse=True)

    def test_query_similar_exclude_deleted(self, store):
        """Test that query_similar excludes soft-deleted by default"""
        # Add memories
        mem1 = Memory.create(content="Python programming")
        mem2 = Memory.create(content="Python coding")
        store.add_memory(mem1)
        store.add_memory(mem2)

        # Soft-delete one
        mem1.metadata.mark_deleted()
        store.update_memory(mem1)

        # Query without deleted
        results = store.query_similar("Python", top_k=5, include_deleted=False)
        assert len(results) == 1
        assert results[0][0].metadata.content == "Python coding"

        # Query with deleted
        results_with_deleted = store.query_similar("Python", top_k=5, include_deleted=True)
        assert len(results_with_deleted) == 2

    def test_query_similar_top_k(self, store):
        """Test that query_similar respects top_k parameter"""
        # Add many memories
        for i in range(10):
            mem = Memory.create(content=f"Topic {i}")
            store.add_memory(mem)

        # Query with top_k=3
        results = store.query_similar("Topic", top_k=3)
        assert len(results) <= 3

    def test_tags_persistence(self, store):
        """Test that tags are correctly stored and retrieved"""
        # Create memory with tags
        memory = Memory.create(
            content="Test content",
            tags=["important", "work", "urgent"]
        )
        store.add_memory(memory)

        # Retrieve and verify tags
        retrieved = store.get_memory(memory.metadata.memory_id)
        assert retrieved.metadata.tags == ["important", "work", "urgent"]

    def test_empty_tags_persistence(self, store):
        """Test that empty tags list is correctly handled"""
        memory = Memory.create(content="Test content", tags=[])
        store.add_memory(memory)

        retrieved = store.get_memory(memory.metadata.memory_id)
        assert retrieved.metadata.tags == []

    def test_superseded_by_persistence(self, store):
        """Test that superseded_by field is correctly stored"""
        # Create two memories
        mem1 = Memory.create(content="Old preference")
        mem2 = Memory.create(content="New preference")
        store.add_memory(mem1)
        store.add_memory(mem2)

        # Mark mem1 as superseded
        mem1.metadata.supersede(mem2.metadata.memory_id)
        store.update_memory(mem1)

        # Retrieve and verify
        retrieved = store.get_memory(mem1.metadata.memory_id)
        assert retrieved.metadata.superseded_by == mem2.metadata.memory_id

    def test_soft_delete_fields(self, store):
        """Test that soft-delete fields are correctly stored"""
        memory = Memory.create(content="Test content")
        store.add_memory(memory)

        # Mark as deleted
        memory.metadata.mark_deleted()
        store.update_memory(memory)

        # Retrieve and verify
        retrieved = store.get_memory(memory.metadata.memory_id)
        assert retrieved.metadata.is_deleted is True
        assert retrieved.metadata.deleted_at is not None
        assert retrieved.metadata.deleted_at > 0

    def test_reset(self, store):
        """Test resetting the store"""
        # Add memories
        for i in range(5):
            mem = Memory.create(content=f"Memory {i}")
            store.add_memory(mem)

        assert store.count_memories() == 5

        # Reset
        store.reset()

        # Verify all gone
        assert store.count_memories() == 0

    def test_metadata_roundtrip(self, store):
        """Test that all metadata fields survive storage and retrieval"""
        # Create memory with all fields set
        memory = Memory.create(
            content="Complete metadata test",
            source="user_stated",
            confidence=0.85,
            tags=["test", "complete"]
        )
        memory.metadata.decay_score = 0.7
        memory.metadata.access_count = 3
        memory.metadata.mark_accessed()

        store.add_memory(memory)

        # Retrieve and verify all fields
        retrieved = store.get_memory(memory.metadata.memory_id)
        assert retrieved.metadata.memory_id == memory.metadata.memory_id
        assert retrieved.metadata.content == memory.metadata.content
        assert retrieved.metadata.source == memory.metadata.source
        assert retrieved.metadata.confidence == memory.metadata.confidence
        assert retrieved.metadata.tags == memory.metadata.tags
        assert retrieved.metadata.decay_score == memory.metadata.decay_score
        assert retrieved.metadata.access_count == memory.metadata.access_count
        assert retrieved.metadata.is_deleted is False
        assert retrieved.metadata.superseded_by is None
