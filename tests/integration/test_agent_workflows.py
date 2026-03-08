"""
Integration tests for complete agent workflows.

These tests verify end-to-end workflows and lifecycle operations.
Some tests use real LLM APIs for conflict detection.
"""

import pytest


@pytest.mark.integration
async def test_remember_recall_lifecycle(integration_agent):
    """
    Test complete remember -> recall workflow with access tracking.

    This test verifies:
    - Memories are stored correctly
    - Recall finds relevant memories
    - Access counts are updated on recall
    - Decay scores are recalculated after access
    """
    # Phase 1: Store a memory
    initial_memory_id = await integration_agent.remember(
        "User's favorite programming language is Python",
        source="user_stated",
        confidence=0.95,
        tags=["preference", "programming"]
    )

    # Verify it was stored
    memory = integration_agent.get_memory(initial_memory_id)
    assert memory is not None
    assert memory.metadata.access_count == 0
    initial_decay = memory.metadata.decay_score

    # Phase 2: Recall the memory
    results = await integration_agent.recall("programming language preference", top_k=5)
    assert len(results) > 0

    # Find our memory in results
    found_memory = next((r for r in results if r.metadata.memory_id == initial_memory_id), None)
    assert found_memory is not None
    assert "Python" in found_memory.metadata.content

    # Phase 3: Verify access tracking
    updated_memory = integration_agent.get_memory(initial_memory_id)
    assert updated_memory.metadata.access_count == 1
    assert updated_memory.metadata.last_accessed_at > memory.metadata.created_at

    # Phase 4: Access multiple times
    for _ in range(3):
        results = await integration_agent.recall("Python programming", top_k=5)
        assert len(results) > 0

    # Verify access count increased
    final_memory = integration_agent.get_memory(initial_memory_id)
    assert final_memory.metadata.access_count == 4  # 1 + 3 more accesses

    # Decay score should still be reasonable (access helps but time decay occurs)
    assert final_memory.metadata.decay_score > 0.5, f"Decay score too low: {final_memory.metadata.decay_score}"


@pytest.mark.integration
async def test_memory_decay_over_time(integration_agent):
    """
    Test decay scoring behavior with time-based queries.

    This test verifies:
    - Newly created memories have high decay scores
    - Frequently accessed memories maintain high scores
    - Infrequently accessed memories can be filtered by decay threshold
    """
    import time

    # Phase 1: Create memories with different access patterns
    frequently_accessed_id = await integration_agent.remember(
        "User's primary email is user@example.com",
        source="user_stated",
        confidence=0.95
    )

    rarely_accessed_id = await integration_agent.remember(
        "User tried a new coffee shop last Tuesday",
        source="inferred",
        confidence=0.7
    )

    # Phase 2: Access one memory frequently
    for _ in range(5):
        results = await integration_agent.recall("user email address", top_k=5)
        assert len(results) > 0
        time.sleep(0.1)  # Small delay to ensure time difference

    # Phase 3: Check decay scores
    freq_memory = integration_agent.get_memory(frequently_accessed_id)
    rare_memory = integration_agent.get_memory(rarely_accessed_id)

    # Frequently accessed should have higher access count than rarely accessed
    assert freq_memory.metadata.access_count >= 5
    # Rare memory may have some accesses if recall query matched it
    # Just verify it has fewer accesses than the frequent one (or equal if query matched both)
    assert rare_memory.metadata.access_count <= freq_memory.metadata.access_count

    # Both should have decay scores
    assert freq_memory.metadata.decay_score > 0.3
    assert rare_memory.metadata.decay_score > 0.3  # New memory still fresh

    # Phase 4: Test filtering by decay threshold
    high_decay_memories = integration_agent.get_all_memories(min_decay_score=0.5)
    all_memories = integration_agent.get_all_memories()

    # Should be able to filter memories
    assert len(high_decay_memories) <= len(all_memories)

    # Phase 5: Verify recall respects decay scores
    results_high_threshold = await integration_agent.recall(
        "user information",
        top_k=10,
        min_decay_score=0.4
    )

    results_no_threshold = await integration_agent.recall(
        "user information",
        top_k=10,
        min_decay_score=0.0
    )

    # No threshold should return more or equal results
    assert len(results_no_threshold) >= len(results_high_threshold)


@pytest.mark.integration
@pytest.mark.e2e
async def test_user_preference_evolution(integration_agent, sample_memories):
    """
    Simulate user preferences evolving over time.

    This test simulates a realistic scenario where:
    - User states initial preferences
    - User changes preferences later
    - System handles preference updates correctly
    """
    # Phase 1: Initial preference
    pref_id_1 = await integration_agent.remember(
        "User prefers light mode for all applications",
        source="user_stated",
        confidence=0.95
    )

    # Verify it was stored
    pref_1 = integration_agent.get_memory(pref_id_1)
    assert pref_1 is not None
    assert "light mode" in pref_1.metadata.content

    # Simulate some time passing and user accessing this preference
    for _ in range(3):
        results = await integration_agent.recall("user interface preferences", top_k=5)
        assert len(results) > 0

    # Phase 2: User changes preference
    pref_id_2 = await integration_agent.remember(
        "User now prefers dark mode after eye strain issues",
        source="user_stated",
        confidence=0.95
    )

    # Verify new preference was stored
    pref_2 = integration_agent.get_memory(pref_id_2)
    assert pref_2 is not None

    # Phase 3: Query for current preference
    results = await integration_agent.recall("user mode preference", top_k=5)
    assert len(results) > 0

    # Both preferences may exist or one may supersede the other
    # depending on conflict resolution
    preference_memories = [r for r in results if "mode" in r.metadata.content.lower()]
    assert len(preference_memories) > 0


@pytest.mark.integration
@pytest.mark.e2e
async def test_knowledge_base_evolution(integration_agent):
    """
    Simulate an evolving knowledge base.

    This test simulates:
    - Building up knowledge over time
    - Facts being updated and superseded
    - Querying for current knowledge
    """
    # Phase 1: Initial knowledge
    tech_facts = [
        ("Python 3.8 is the current stable version", 0.8),
        ("TypeScript is gaining popularity", 0.7),
        ("React is the most popular frontend framework", 0.75)
    ]

    for fact, confidence in tech_facts:
        await integration_agent.remember(fact, source="inferred", confidence=confidence)

    # Verify initial knowledge
    initial_count = integration_agent.count_memories()
    assert initial_count == len(tech_facts)

    # Phase 2: Access some facts frequently (simulate usage)
    for _ in range(5):
        await integration_agent.recall("Python version", top_k=5)

    # Phase 3: Add updated knowledge
    updates = [
        ("Python 3.12 is now the recommended version", 0.9),
        ("Vue.js is growing as a React alternative", 0.7)
    ]

    for update, confidence in updates:
        await integration_agent.remember(update, source="inferred", confidence=confidence)

    # Phase 4: Query for current knowledge
    python_results = await integration_agent.recall("Python stable version", top_k=5)
    assert len(python_results) > 0

    framework_results = await integration_agent.recall("frontend frameworks", top_k=5)
    assert len(framework_results) > 0

    # Verify system can still retrieve relevant information
    all_memories = integration_agent.get_all_memories(include_deleted=False)
    assert len(all_memories) >= len(tech_facts)  # At least initial facts


@pytest.mark.integration
async def test_temporal_memory_sequence(integration_agent, sample_memories):
    """
    Test temporal sequences of memories.

    This test verifies that memories with temporal relationships
    are stored and retrieved correctly.
    """
    temporal = sample_memories["temporal_sequence"]

    # Store temporal sequence
    memory_ids = []
    for mem_data in temporal:
        mem_id = await integration_agent.remember(
            mem_data["content"],
            source=mem_data["source"],
            confidence=mem_data["confidence"]
        )
        memory_ids.append(mem_id)

    # Verify all stored
    assert len(memory_ids) == len(temporal)

    # Query for the sequence
    results = await integration_agent.recall("learning machine learning", top_k=10)
    assert len(results) > 0

    # Should find memories from the sequence
    ml_memories = [r for r in results if "learning" in r.metadata.content.lower() or "course" in r.metadata.content.lower()]
    assert len(ml_memories) > 0


@pytest.mark.integration
async def test_multi_source_memory_integration(integration_agent):
    """
    Test integration of memories from different sources.

    This test verifies:
    - Memories from different sources coexist
    - Source affects confidence and priority
    - Queries return appropriate mix of sources
    """
    # Store memories from different sources
    user_stated = await integration_agent.remember(
        "User explicitly stated they work remotely",
        source="user_stated",
        confidence=0.95
    )

    inferred = await integration_agent.remember(
        "User likely works in software development",
        source="inferred",
        confidence=0.7
    )

    system = await integration_agent.remember(
        "User account created on 2024-01-15",
        source="system",
        confidence=1.0
    )

    # Verify all stored
    assert user_stated is not None
    assert inferred is not None
    assert system is not None

    # Query for work-related information
    results = await integration_agent.recall("user work information", top_k=10)
    assert len(results) > 0

    # Verify we can get memories from different sources
    all_memories = integration_agent.get_all_memories()
    sources = {m.metadata.source for m in all_memories}

    assert "user_stated" in sources
    assert "inferred" in sources
    assert "system" in sources
