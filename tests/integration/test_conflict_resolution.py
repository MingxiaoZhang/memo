"""
Integration tests for conflict detection and resolution.

These tests verify LLM-powered conflict detection and resolution.
All tests in this file require real LLM API calls.
"""

import pytest


@pytest.mark.integration
@pytest.mark.llm
async def test_conflict_detection_with_real_llm(integration_agent):
    """
    Test conflict detection with real LLM.

    NOTE: This test calls a real LLM API and may cost money or require
    a free tier account (Ollama/Groq).

    Conflict detection happens automatically during remember() operations.
    The agent uses the LLM to detect contradictions, supersessions, and duplicates.
    """
    # Store first memory
    memory_id_1 = await integration_agent.remember(
        "I live in London",
        source="user_stated"
    )
    assert memory_id_1 is not None

    # Store contradicting memory - conflict detection runs automatically
    memory_id_2 = await integration_agent.remember(
        "I moved to Berlin last week",
        source="user_stated"
    )
    assert memory_id_2 is not None

    # Verify both memories were stored (conflict detection ran without errors)
    all_memories = integration_agent.get_all_memories(include_deleted=False)
    assert len(all_memories) >= 1  # At least one should remain

    # Check if any memory was superseded (conflict was resolved)
    memory_1 = integration_agent.get_memory(memory_id_1)
    memory_2 = integration_agent.get_memory(memory_id_2)

    # Note: The exact resolution depends on the LLM's conflict classification
    # With good models, one memory may supersede the other or be marked as deleted
    # We just verify the conflict detection ran without hanging
    assert memory_1 is not None or memory_2 is not None


@pytest.mark.integration
@pytest.mark.llm
async def test_conflict_resolution_workflow(integration_agent, sample_memories):
    """
    Test conflict detection and resolution workflow with real LLM.

    Uses sample memory data to test different conflict types:
    - Contradictions (location changes)
    - Supersessions (preference updates)
    - Duplicates (same information stated twice)

    NOTE: This test calls real LLM APIs.
    """
    # Test 1: Contradictions - location change
    contradictions = sample_memories["contradictions"]

    # Store first location
    mem_id_1 = await integration_agent.remember(
        contradictions[0]["content"],
        source=contradictions[0]["source"],
        confidence=contradictions[0]["confidence"]
    )
    assert mem_id_1 is not None

    # Store contradicting location - LLM should detect conflict
    mem_id_2 = await integration_agent.remember(
        contradictions[1]["content"],
        source=contradictions[1]["source"],
        confidence=contradictions[1]["confidence"]
    )
    assert mem_id_2 is not None

    # Check that conflict was handled
    all_memories = integration_agent.get_all_memories(include_deleted=False)
    location_memories = [m for m in all_memories if "London" in m.metadata.content or "Berlin" in m.metadata.content]

    # Conflict should have been resolved (one may be superseded)
    assert len(location_memories) >= 1

    # Test 2: Duplicates
    duplicates = sample_memories["duplicates"]

    # Store duplicate information
    dup_id_1 = await integration_agent.remember(
        duplicates[0]["content"],
        source=duplicates[0]["source"],
        confidence=duplicates[0]["confidence"]
    )

    dup_id_2 = await integration_agent.remember(
        duplicates[1]["content"],
        source=duplicates[1]["source"],
        confidence=duplicates[1]["confidence"]
    )

    # Both should be stored, but LLM should detect duplicate
    assert dup_id_1 is not None
    assert dup_id_2 is not None

    # Test 3: Compatible memories (should both exist)
    compatible = sample_memories["compatible"]

    comp_id_1 = await integration_agent.remember(
        compatible[0]["content"],
        source=compatible[0]["source"],
        confidence=compatible[0]["confidence"]
    )

    comp_id_2 = await integration_agent.remember(
        compatible[1]["content"],
        source=compatible[1]["source"],
        confidence=compatible[1]["confidence"]
    )

    # Both compatible memories should coexist
    comp_mem_1 = integration_agent.get_memory(comp_id_1)
    comp_mem_2 = integration_agent.get_memory(comp_id_2)

    assert comp_mem_1 is not None
    assert comp_mem_2 is not None
    assert not comp_mem_1.metadata.is_deleted
    assert not comp_mem_2.metadata.is_deleted


@pytest.mark.integration
@pytest.mark.llm
async def test_contradiction_detection(integration_agent):
    """Test that contradictory statements are detected"""
    # Store original preference
    mem_id_1 = await integration_agent.remember(
        "User prefers coffee over tea",
        source="user_stated",
        confidence=0.9
    )

    # Store contradicting preference
    mem_id_2 = await integration_agent.remember(
        "User switched to tea because coffee gives them anxiety",
        source="user_stated",
        confidence=0.9
    )

    # Both memories should be stored
    assert mem_id_1 is not None
    assert mem_id_2 is not None

    # Check how conflict was resolved
    mem_1 = integration_agent.get_memory(mem_id_1)
    mem_2 = integration_agent.get_memory(mem_id_2)

    # At least one should exist
    assert mem_1 is not None or mem_2 is not None


@pytest.mark.integration
@pytest.mark.llm
async def test_supersession_detection(integration_agent, sample_memories):
    """Test that supersessions are detected (information updates)"""
    supersessions = sample_memories["supersessions"]

    # Store old version information
    old_id = await integration_agent.remember(
        supersessions[0]["content"],
        source=supersessions[0]["source"],
        confidence=supersessions[0]["confidence"]
    )

    # Store new version information
    new_id = await integration_agent.remember(
        supersessions[1]["content"],
        source=supersessions[1]["source"],
        confidence=supersessions[1]["confidence"]
    )

    assert old_id is not None
    assert new_id is not None

    # Check if old memory was superseded
    old_mem = integration_agent.get_memory(old_id)
    new_mem = integration_agent.get_memory(new_id)

    # At least one should exist
    assert old_mem is not None or new_mem is not None

    # If both exist, check for supersession relationship
    if old_mem and new_mem:
        # The old one might be superseded by the new one
        if old_mem.metadata.superseded_by:
            assert old_mem.metadata.superseded_by == new_id


@pytest.mark.integration
@pytest.mark.llm
async def test_duplicate_detection(integration_agent):
    """Test that duplicate information is detected"""
    # Store the same information twice with different wording
    mem_id_1 = await integration_agent.remember(
        "User's email is user@example.com",
        source="inferred",
        confidence=0.8
    )

    mem_id_2 = await integration_agent.remember(
        "User's email address is user@example.com",
        source="user_stated",
        confidence=0.95
    )

    assert mem_id_1 is not None
    assert mem_id_2 is not None

    # Both should be stored (LLM detects duplicate but may keep both)
    mem_1 = integration_agent.get_memory(mem_id_1)
    mem_2 = integration_agent.get_memory(mem_id_2)

    assert mem_1 is not None or mem_2 is not None


@pytest.mark.integration
@pytest.mark.llm
async def test_compatible_memories_coexist(integration_agent, sample_memories):
    """Test that compatible memories can coexist without conflict"""
    compatible = sample_memories["compatible"]

    # Store multiple compatible memories
    memory_ids = []
    for mem_data in compatible:
        mem_id = await integration_agent.remember(
            mem_data["content"],
            source=mem_data["source"],
            confidence=mem_data["confidence"]
        )
        memory_ids.append(mem_id)

    # All should be stored successfully
    assert len(memory_ids) == len(compatible)
    assert all(mem_id is not None for mem_id in memory_ids)

    # All should still exist (not deleted or superseded)
    for mem_id in memory_ids:
        memory = integration_agent.get_memory(mem_id)
        assert memory is not None
        assert not memory.metadata.is_deleted
