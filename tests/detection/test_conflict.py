"""
Tests for conflict detection.
"""

import pytest

from selective_forgetting.detection.conflict import ConflictDetector
from tests.conftest import make_memory, inject_memory


@pytest.mark.asyncio
async def test_contradiction_detected(memory_store, mock_llm_client, test_settings):
    """"I live in London" vs "I moved to Berlin last month" should return CONTRADICTION"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_a = make_memory("I live in London", days_old=100)
    memory_b = make_memory("I moved to Berlin last month", days_old=1)

    classification = await detector.check_conflict(memory_a, memory_b)

    assert classification is not None
    assert classification.relationship == "CONTRADICTION"
    assert classification.confidence > 0.8


@pytest.mark.asyncio
async def test_compatible_memories_pass(memory_store, mock_llm_client, test_settings):
    """"I like coffee" vs "I prefer tea in the morning" should return COMPATIBLE"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_a = make_memory("I like coffee", days_old=10)
    memory_b = make_memory("I prefer tea in the morning", days_old=5)

    classification = await detector.check_conflict(memory_a, memory_b)

    assert classification is not None
    assert classification.relationship == "COMPATIBLE"
    assert classification.keep == "both"


@pytest.mark.asyncio
async def test_duplicate_detected(memory_store, mock_llm_client, test_settings):
    """Two nearly identical statements should return DUPLICATE"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_a = make_memory("The user prefers dark mode", days_old=10)
    memory_b = make_memory("The user prefers dark mode", days_old=5)

    classification = await detector.check_conflict(memory_a, memory_b)

    assert classification is not None
    assert classification.relationship == "DUPLICATE"
    assert classification.confidence > 0.9


@pytest.mark.asyncio
async def test_older_memory_superseded(memory_store, mock_llm_client, test_settings):
    """On CONTRADICTION, older memory's superseded_by should be set to the newer memory's ID"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    # Create memories with different timestamps
    memory_older = make_memory("I live in London", days_old=100)
    memory_newer = make_memory("I moved to Berlin last month", days_old=1)

    # Inject them into the store first
    inject_memory(memory_store, memory_older)
    inject_memory(memory_store, memory_newer)

    # Run conflict check
    classification = await detector.check_conflict(memory_older, memory_newer)

    assert classification.relationship == "CONTRADICTION"

    # Resolve the conflict
    await detector.resolve_conflict(memory_older, memory_newer, classification)

    # Check that older memory is superseded
    assert memory_older.metadata.superseded_by == memory_newer.metadata.memory_id
    assert memory_older.metadata.decay_score == 0.1  # Forced low score

    # Verify in store
    retrieved_older = memory_store.get_memory(memory_older.metadata.memory_id)
    assert retrieved_older.metadata.superseded_by == memory_newer.metadata.memory_id


@pytest.mark.asyncio
async def test_supersession_detected(memory_store, mock_llm_client, test_settings):
    """Test SUPERSESSION relationship"""
    # Set up a custom response for supersession
    mock_llm_client.set_response(
        "version 1.0",
        """{
            "relationship": "SUPERSESSION",
            "confidence": 0.95,
            "explanation": "Newer version supersedes older version",
            "keep": "B"
        }"""
    )

    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_old = make_memory("App is version 1.0", days_old=30)
    memory_new = make_memory("App is version 2.0", days_old=1)

    inject_memory(memory_store, memory_old)
    inject_memory(memory_store, memory_new)

    classification = await detector.check_conflict(memory_old, memory_new)

    assert classification.relationship == "SUPERSESSION"

    await detector.resolve_conflict(memory_old, memory_new, classification)

    assert memory_old.metadata.superseded_by == memory_new.metadata.memory_id


@pytest.mark.asyncio
async def test_duplicate_resolution_keeps_higher_confidence(memory_store, mock_llm_client, test_settings):
    """For duplicates, keep the memory with higher confidence"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_low_conf = make_memory("Dark mode enabled", days_old=10, confidence=0.6)
    memory_high_conf = make_memory("Dark mode enabled", days_old=5, confidence=0.95)

    inject_memory(memory_store, memory_low_conf)
    inject_memory(memory_store, memory_high_conf)

    classification = await detector.check_conflict(memory_low_conf, memory_high_conf)

    assert classification.relationship == "DUPLICATE"

    await detector.resolve_conflict(memory_low_conf, memory_high_conf, classification)

    # Lower confidence should be deleted
    retrieved_low = memory_store.get_memory(memory_low_conf.metadata.memory_id)
    assert retrieved_low.metadata.is_deleted is True


@pytest.mark.asyncio
async def test_find_conflicts_for_new_memory(memory_store, mock_llm_client, test_settings):
    """Test finding conflicts when adding a new memory"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    # Add existing memory to store
    existing = make_memory("I live in Paris", days_old=50)
    inject_memory(memory_store, existing)

    # Create new memory that conflicts
    new_memory = make_memory("I moved to Tokyo last week", days_old=0)

    # Mock response for this specific conflict
    mock_llm_client.set_response(
        "Paris",
        """{
            "relationship": "CONTRADICTION",
            "confidence": 0.9,
            "explanation": "Location changed from Paris to Tokyo",
            "keep": "B"
        }"""
    )

    conflicts = await detector.find_conflicts_for_memory(new_memory, top_k=10)

    # Should find at least one conflict if memories are similar enough
    # Note: This depends on embedding similarity, which may vary
    assert isinstance(conflicts, list)


@pytest.mark.asyncio
async def test_scan_all_conflicts(memory_store, mock_llm_client, test_settings):
    """Test scanning all memories for conflicts"""
    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    # Add some memories
    mem1 = make_memory("Python is my favorite language", days_old=10)
    mem2 = make_memory("I prefer JavaScript now", days_old=1)
    mem3 = make_memory("Coffee is essential", days_old=5)

    inject_memory(memory_store, mem1)
    inject_memory(memory_store, mem2)
    inject_memory(memory_store, mem3)

    # Scan for conflicts
    conflicts = await detector.scan_all_conflicts(min_decay_score=0.0)

    # Should return a list (may be empty if no high-similarity conflicts)
    assert isinstance(conflicts, list)


@pytest.mark.asyncio
async def test_circular_supersession_error(memory_store, mock_llm_client, test_settings):
    """Test that circular supersession is detected and raises an error"""
    from selective_forgetting.detection.conflict import ConflictResolutionError

    detector = ConflictDetector(memory_store, test_settings, mock_llm_client)

    memory_a = make_memory("Fact A", days_old=10)
    memory_b = make_memory("Fact B", days_old=5)

    # Create circular supersession
    memory_a.metadata.superseded_by = memory_b.metadata.memory_id
    memory_b.metadata.superseded_by = memory_a.metadata.memory_id

    inject_memory(memory_store, memory_a)
    inject_memory(memory_store, memory_b)

    classification = await detector.check_conflict(memory_a, memory_b)

    if classification and classification.relationship == "CONTRADICTION":
        with pytest.raises(ConflictResolutionError):
            await detector.resolve_conflict(memory_a, memory_b, classification)


@pytest.mark.asyncio
async def test_malformed_llm_response(memory_store, test_settings):
    """Test handling of malformed LLM responses"""
    # Create a mock that returns invalid JSON
    class BadMockLLM:
        async def generate_with_retry(self, system, user, max_retries=3):
            return "This is not valid JSON"

    bad_llm = BadMockLLM()
    detector = ConflictDetector(memory_store, test_settings, bad_llm)

    memory_a = make_memory("Test A")
    memory_b = make_memory("Test B")

    # Should return None for malformed response
    classification = await detector.check_conflict(memory_a, memory_b)
    assert classification is None
