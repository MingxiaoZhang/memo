"""
Unit tests for core data models.
"""

import time
import pytest
from selective_forgetting.core.models import MemoryMetadata, Memory, ConflictClassification


class TestMemoryMetadata:
    """Tests for MemoryMetadata model"""

    def test_default_values(self):
        """Test that default values are set correctly"""
        metadata = MemoryMetadata(content="Test memory")

        assert metadata.content == "Test memory"
        assert metadata.access_count == 0
        assert metadata.decay_score == 1.0
        assert metadata.source == "inferred"
        assert metadata.confidence == 0.6
        assert not metadata.is_deleted
        assert metadata.deleted_at is None
        assert metadata.superseded_by is None
        assert metadata.tags == []

    def test_memory_id_is_unique(self):
        """Test that each memory gets a unique ID"""
        mem1 = MemoryMetadata(content="Memory 1")
        mem2 = MemoryMetadata(content="Memory 2")

        assert mem1.memory_id != mem2.memory_id
        assert len(mem1.memory_id) == 36  # UUID4 format

    def test_timestamps_are_set(self):
        """Test that timestamps are automatically set"""
        before = time.time()
        metadata = MemoryMetadata(content="Test")
        after = time.time()

        assert before <= metadata.created_at <= after
        assert before <= metadata.last_accessed_at <= after

    def test_custom_values(self):
        """Test creating metadata with custom values"""
        metadata = MemoryMetadata(
            content="Custom memory",
            source="user_stated",
            confidence=0.95,
            tags=["important", "preference"],
            decay_score=0.8
        )

        assert metadata.source == "user_stated"
        assert metadata.confidence == 0.95
        assert metadata.tags == ["important", "preference"]
        assert metadata.decay_score == 0.8

    def test_mark_accessed(self):
        """Test the mark_accessed method updates access tracking"""
        metadata = MemoryMetadata(content="Test")
        original_accessed = metadata.last_accessed_at
        original_count = metadata.access_count

        time.sleep(0.01)  # Small delay to ensure timestamp changes
        metadata.mark_accessed()

        assert metadata.access_count == original_count + 1
        assert metadata.last_accessed_at > original_accessed

    def test_mark_deleted(self):
        """Test the mark_deleted method"""
        metadata = MemoryMetadata(content="Test")
        assert not metadata.is_deleted

        before = time.time()
        metadata.mark_deleted()
        after = time.time()

        assert metadata.is_deleted
        assert before <= metadata.deleted_at <= after

    def test_validation_decay_score_range(self):
        """Test that decay_score is validated to be between 0 and 1"""
        # Valid values
        MemoryMetadata(content="Test", decay_score=0.0)
        MemoryMetadata(content="Test", decay_score=1.0)
        MemoryMetadata(content="Test", decay_score=0.5)

        # Invalid values
        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", decay_score=-0.1)

        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", decay_score=1.1)

    def test_validation_confidence_range(self):
        """Test that confidence is validated to be between 0 and 1"""
        # Valid values
        MemoryMetadata(content="Test", confidence=0.0)
        MemoryMetadata(content="Test", confidence=1.0)

        # Invalid values
        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", confidence=-0.1)

        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", confidence=1.1)

    def test_validation_access_count_non_negative(self):
        """Test that access_count cannot be negative"""
        MemoryMetadata(content="Test", access_count=0)
        MemoryMetadata(content="Test", access_count=100)

        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", access_count=-1)

    def test_validation_source_enum(self):
        """Test that source must be one of the valid options"""
        # Valid values
        MemoryMetadata(content="Test", source="user_stated")
        MemoryMetadata(content="Test", source="inferred")
        MemoryMetadata(content="Test", source="system")

        # Invalid value
        with pytest.raises(ValueError):
            MemoryMetadata(content="Test", source="invalid_source")


class TestMemory:
    """Tests for Memory model"""

    def test_create_with_defaults(self):
        """Test Memory.create() with default values"""
        memory = Memory.create(content="Test memory")

        assert memory.metadata.content == "Test memory"
        assert memory.metadata.source == "inferred"
        assert memory.metadata.confidence == 0.6
        assert memory.embedding is None

    def test_create_with_custom_values(self):
        """Test Memory.create() with custom values"""
        memory = Memory.create(
            content="Custom memory",
            source="user_stated",
            tags=["important"],
            confidence=0.95
        )

        assert memory.metadata.content == "Custom memory"
        assert memory.metadata.source == "user_stated"
        assert memory.metadata.tags == ["important"]
        assert memory.metadata.confidence == 0.95

    def test_memory_with_embedding(self):
        """Test Memory with embedding vector"""
        embedding = [0.1, 0.2, 0.3]
        metadata = MemoryMetadata(content="Test")
        memory = Memory(metadata=metadata, embedding=embedding)

        assert memory.embedding == embedding

    def test_memory_serialization(self):
        """Test that Memory can be serialized to dict"""
        memory = Memory.create(content="Test")
        data = memory.model_dump()

        assert "metadata" in data
        assert "embedding" in data
        assert data["metadata"]["content"] == "Test"


class TestConflictClassification:
    """Tests for ConflictClassification model"""

    def test_valid_relationships(self):
        """Test all valid relationship types"""
        relationships = ["CONTRADICTION", "SUPERSESSION", "DUPLICATE", "COMPATIBLE"]

        for rel in relationships:
            classification = ConflictClassification(
                relationship=rel,
                confidence=0.9,
                explanation="Test",
                keep="A"
            )
            assert classification.relationship == rel

    def test_invalid_relationship(self):
        """Test that invalid relationship types are rejected"""
        with pytest.raises(ValueError):
            ConflictClassification(
                relationship="INVALID",
                confidence=0.9,
                explanation="Test",
                keep="A"
            )

    def test_confidence_validation(self):
        """Test confidence must be between 0 and 1"""
        # Valid
        ConflictClassification(
            relationship="COMPATIBLE",
            confidence=0.0,
            explanation="Test",
            keep="both"
        )

        ConflictClassification(
            relationship="COMPATIBLE",
            confidence=1.0,
            explanation="Test",
            keep="both"
        )

        # Invalid
        with pytest.raises(ValueError):
            ConflictClassification(
                relationship="COMPATIBLE",
                confidence=1.5,
                explanation="Test",
                keep="both"
            )

    def test_keep_options(self):
        """Test valid keep options"""
        valid_keep = ["A", "B", "both"]

        for keep_val in valid_keep:
            classification = ConflictClassification(
                relationship="COMPATIBLE",
                confidence=0.9,
                explanation="Test",
                keep=keep_val
            )
            assert classification.keep == keep_val

    def test_invalid_keep_option(self):
        """Test that invalid keep options are rejected"""
        with pytest.raises(ValueError):
            ConflictClassification(
                relationship="COMPATIBLE",
                confidence=0.9,
                explanation="Test",
                keep="invalid"
            )

    def test_all_fields_present(self):
        """Test that all required fields must be provided"""
        classification = ConflictClassification(
            relationship="SUPERSESSION",
            confidence=0.85,
            explanation="Memory B supersedes Memory A",
            keep="B"
        )

        assert classification.relationship == "SUPERSESSION"
        assert classification.confidence == 0.85
        assert classification.explanation == "Memory B supersedes Memory A"
        assert classification.keep == "B"
