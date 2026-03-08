"""
Integration tests for performance and concurrent operations.

These tests verify:
- Batch operations
- Concurrent memory operations
- Performance under load

Tests marked with @pytest.mark.slow may take longer to run.
"""

import pytest


@pytest.mark.integration
@pytest.mark.llm
async def test_batch_operations(integration_agent):
    """
    Test batch memory operations to debug LLM agent hanging issues.

    This test stores multiple memories in sequence and verifies that:
    - Batch remember operations complete without hanging
    - LLM conflict detection works across multiple memories
    - Recall operations work correctly on batched data
    """
    print("\n" + "="*60)
    print("TEST STARTED - Batch Operations")
    print("="*60)

    # Store memories in batch with verbose logging
    memory_ids = []
    for i in range(5):
        print(f"\n[{i}] Starting remember() call...")
        memory_id = await integration_agent.remember(f"Memory {i}")
        memory_ids.append(memory_id)
        print(f"[{i}] Completed. Memory ID: {memory_id[:12]}...")
        print(f"[{i}] Current count: {integration_agent.count_memories()}")

    print("\n" + "-"*60)
    print(f"Batch remember completed: {len(memory_ids)} memories stored")
    print("-"*60)

    # Verify all memories were stored
    assert len(memory_ids) == 5
    assert all(memory_id is not None for memory_id in memory_ids)

    # Verify count matches
    count = integration_agent.count_memories()
    assert count == 5
    print(f"Memory count verified: {count}")

    # Verify batch retrieval
    all_memories = integration_agent.get_all_memories()
    assert len(all_memories) == 5
    print(f"Batch retrieval verified: {len(all_memories)} memories")

    # Test batch recall
    print("\nTesting batch recall...")
    results = await integration_agent.recall("Memory", top_k=5, min_decay_score=0.0)
    assert len(results) > 0, "Should recall at least some memories"
    print(f"Batch recall verified: {len(results)} results returned")
    for idx, mem in enumerate(results):
        print(f"  [{idx}] {mem.metadata.content} (decay: {mem.metadata.decay_score:.3f})")

    print("\n" + "="*60)
    print("TEST DONE")
    print("="*60)


@pytest.mark.integration
@pytest.mark.slow
async def test_concurrent_operations(integration_agent):
    """
    Test concurrent remember/recall operations.

    This test verifies:
    - Multiple remember operations can run concurrently
    - Multiple recall operations can run concurrently
    - Mixed operations don't cause race conditions
    - All operations complete successfully
    """
    import asyncio

    # Phase 1: Concurrent remember operations
    async def remember_task(content: str, index: int):
        memory_id = await integration_agent.remember(
            f"{content} {index}",
            source="inferred",
            confidence=0.8
        )
        return memory_id

    # Launch 10 concurrent remember operations
    remember_tasks = [remember_task("Concurrent memory", i) for i in range(10)]
    memory_ids = await asyncio.gather(*remember_tasks)

    # Verify all succeeded
    assert len(memory_ids) == 10
    assert all(mem_id is not None for mem_id in memory_ids)
    assert len(set(memory_ids)) == 10  # All unique IDs

    # Verify most were stored (conflict detection may remove duplicates)
    count = integration_agent.count_memories()
    assert count >= 8, f"Expected at least 8 memories, got {count}"

    # Phase 2: Concurrent recall operations
    async def recall_task(query: str):
        results = await integration_agent.recall(query, top_k=5, min_decay_score=0.0)
        return results

    # Launch 5 concurrent recall operations
    recall_tasks = [recall_task("Concurrent") for _ in range(5)]
    recall_results = await asyncio.gather(*recall_tasks)

    # Verify all succeeded
    assert len(recall_results) == 5
    assert all(len(results) > 0 for results in recall_results)

    # Phase 3: Mixed concurrent operations
    async def mixed_operations():
        remember_op = integration_agent.remember("Mixed operation memory", source="inferred")
        recall_op = integration_agent.recall("concurrent memory", top_k=5, min_decay_score=0.0)
        return await asyncio.gather(remember_op, recall_op)

    mixed_tasks = [mixed_operations() for _ in range(3)]
    mixed_results = await asyncio.gather(*mixed_tasks)

    # Verify all succeeded
    assert len(mixed_results) == 3
    for mem_id, recall_res in mixed_results:
        assert mem_id is not None
        assert isinstance(recall_res, list)

    # Final verification: Count should include new memories
    # Note: May be slightly less than expected due to conflict detection
    final_count = integration_agent.count_memories()
    assert final_count >= 10, f"Expected at least 10 memories, got {final_count}"


@pytest.mark.integration
@pytest.mark.slow
async def test_bulk_insert_performance(integration_agent):
    """
    Test inserting a large number of memories with diverse content.

    This test verifies:
    - System can handle bulk inserts
    - Memory usage remains reasonable
    - Operations complete in reasonable time

    Note: Uses diverse content to avoid triggering extensive conflict detection.
    """
    import time

    # Reduced from 50 to 20 for reasonable test time with LLM calls
    num_memories = 20
    start_time = time.time()

    # Insert memories with diverse topics to avoid conflict detection overhead
    topics = [
        "programming languages", "countries", "colors", "animals", "foods",
        "sports", "musical instruments", "books", "movies", "scientists",
        "cities", "planets", "flowers", "tools", "vehicles",
        "weather patterns", "minerals", "bird species", "tree types", "ocean creatures"
    ]

    memory_ids = []
    for i in range(num_memories):
        memory_id = await integration_agent.remember(
            f"User is interested in learning about {topics[i]} this month",
            source="inferred",
            confidence=0.7
        )
        memory_ids.append(memory_id)

    elapsed = time.time() - start_time

    # Verify all were stored
    assert len(memory_ids) == num_memories
    assert all(mem_id is not None for mem_id in memory_ids)

    # Verify count (may be slightly less due to conflict detection)
    count = integration_agent.count_memories()
    assert count >= num_memories * 0.9, f"Expected at least {num_memories * 0.9} memories, got {count}"

    # Performance check: Should complete in reasonable time
    # Allow ~2 seconds per memory (includes LLM conflict detection)
    max_time = num_memories * 2
    assert elapsed < max_time, f"Bulk insert took {elapsed:.2f}s (expected < {max_time}s)"

    print(f"\nBulk insert performance: {num_memories} memories in {elapsed:.2f}s")
    print(f"Average: {elapsed/num_memories:.3f}s per memory")
    print(f"Final count: {count} memories")


@pytest.mark.integration
@pytest.mark.slow
async def test_query_performance_at_scale(integration_agent):
    """
    Test query performance with a larger dataset.

    This test verifies:
    - Query performance remains acceptable as dataset grows
    - Results are still accurate with many memories
    """
    import time

    # Insert 30 memories with different topics
    topics = ["programming", "cooking", "travel", "sports", "music"]
    memories_per_topic = 6

    for topic in topics:
        for i in range(memories_per_topic):
            await integration_agent.remember(
                f"I enjoy {topic} activity number {i}",
                source="inferred"
            )

    # Verify most stored (conflict detection may remove some)
    total_count = integration_agent.count_memories()
    expected = len(topics) * memories_per_topic
    assert total_count >= expected * 0.8, f"Expected at least {expected * 0.8} memories, got {total_count}"

    # Test query performance for each topic
    for topic in topics:
        start_time = time.time()
        results = await integration_agent.recall(f"{topic} activities", top_k=10)
        elapsed = time.time() - start_time

        # Should find relevant memories
        assert len(results) > 0

        # Verify results are relevant (contain the topic)
        relevant = [r for r in results if topic in r.metadata.content.lower()]
        assert len(relevant) > 0, f"No relevant results found for '{topic}'"

        # Query should be fast (< 5 seconds even with LLM)
        assert elapsed < 5.0, f"Query took {elapsed:.2f}s (expected < 5.0s)"

        print(f"Query '{topic}': {len(results)} results in {elapsed:.3f}s")


@pytest.mark.integration
@pytest.mark.slow
async def test_sequential_batch_operations(integration_agent):
    """
    Test multiple sequential batch operations.

    This test verifies that the system remains stable across multiple
    batch operations performed in sequence.
    """
    num_batches = 5
    batch_size = 10

    for batch_num in range(num_batches):
        print(f"\nBatch {batch_num + 1}/{num_batches}")

        # Insert batch
        batch_ids = []
        for i in range(batch_size):
            memory_id = await integration_agent.remember(
                f"Batch {batch_num} memory {i}",
                source="inferred"
            )
            batch_ids.append(memory_id)

        # Verify batch was stored
        assert len(batch_ids) == batch_size
        assert all(mem_id is not None for mem_id in batch_ids)

        # Query for batch memories
        results = await integration_agent.recall(
            f"Batch {batch_num}",
            top_k=batch_size,
            min_decay_score=0.0
        )

        assert len(results) > 0

    # Final verification
    final_count = integration_agent.count_memories()
    expected_count = num_batches * batch_size
    assert final_count == expected_count

    print(f"\nTotal memories after {num_batches} batches: {final_count}")
