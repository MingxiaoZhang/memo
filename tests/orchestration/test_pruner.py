"""
Tests for the prune orchestrator.
"""

import os
from pathlib import Path

import pytest

from selective_forgetting.orchestration.pruner import PruneOrchestrator
from tests.conftest import make_memory, inject_memory


@pytest.mark.asyncio
async def test_prune_cycle_removes_low_score(memory_store, mock_llm_client, test_settings, tmp_path):
    """Inject a memory with forced decay_score=0.05, run prune cycle, confirm it is soft-deleted"""
    # Use tmp_path for prune logs
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Create a memory with very low decay score
    memory = make_memory("Old forgotten fact", days_old=200, access_count=0)
    memory.metadata.decay_score = 0.05  # Below threshold of 0.15
    inject_memory(memory_store, memory)

    # Verify it exists
    assert memory_store.count_memories(include_deleted=False) == 1

    # Run prune cycle
    report = await orchestrator.run_prune_cycle(dry_run=False)

    # Memory should be pruned (hard deleted since it's inferred and not superseded)
    assert report.memories_pruned >= 1

    # Verify it's deleted
    remaining = memory_store.count_memories(include_deleted=False)
    assert remaining == 0


@pytest.mark.asyncio
async def test_user_stated_not_auto_deleted(memory_store, mock_llm_client, test_settings, tmp_path):
    """A user_stated memory with a low score should be flagged, not deleted"""
    # Use tmp_path for prune logs
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Create a user-stated memory with low decay score
    memory = make_memory(
        "User explicitly said this important fact",
        days_old=200,
        access_count=0,
        source="user_stated",
    )
    memory.metadata.decay_score = 0.05  # Below threshold
    inject_memory(memory_store, memory)

    # Verify it exists
    assert memory_store.count_memories(include_deleted=False) == 1

    # Run prune cycle
    report = await orchestrator.run_prune_cycle(dry_run=False)

    # Should be flagged for review, not deleted
    assert report.memories_flagged_for_review >= 1
    assert report.memories_pruned == 0  # Not actually pruned

    # Verify it still exists
    remaining = memory_store.count_memories(include_deleted=False)
    assert remaining == 1


@pytest.mark.asyncio
async def test_prune_report_is_written(memory_store, mock_llm_client, test_settings, tmp_path):
    """After a cycle, a JSON report file should exist in prune_logs/"""
    # Use tmp_path for prune logs
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Add some memories
    mem1 = make_memory("Memory 1", days_old=10)
    mem2 = make_memory("Memory 2", days_old=20)
    inject_memory(memory_store, mem1)
    inject_memory(memory_store, mem2)

    # Run prune cycle
    report = await orchestrator.run_prune_cycle(dry_run=False)

    # Check that report was written
    report_file = prune_logs_dir / f"{report.cycle_id}.json"
    assert report_file.exists()

    # Verify report contents
    import json
    with open(report_file, "r") as f:
        report_data = json.load(f)

    assert report_data["cycle_id"] == report.cycle_id
    assert "duration_seconds" in report_data
    assert "memories_scanned" in report_data
    assert report_data["memories_scanned"] >= 2


@pytest.mark.asyncio
async def test_dry_run_no_changes(memory_store, mock_llm_client, test_settings, tmp_path):
    """Dry run should not make actual changes"""
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Create a memory that should be pruned
    memory = make_memory("Should be deleted", days_old=200)
    memory.metadata.decay_score = 0.05
    inject_memory(memory_store, memory)

    initial_count = memory_store.count_memories(include_deleted=False)

    # Run dry run
    report = await orchestrator.run_prune_cycle(dry_run=True)

    # Memory count should not change
    final_count = memory_store.count_memories(include_deleted=False)
    assert final_count == initial_count

    # Report should still be written
    report_file = prune_logs_dir / f"{report.cycle_id}.json"
    assert report_file.exists()


@pytest.mark.asyncio
async def test_superseded_memory_soft_deleted(memory_store, mock_llm_client, test_settings, tmp_path):
    """Superseded memories should be soft-deleted, not hard-deleted"""
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Create a superseded memory with low score
    # Make it very old so decay score stays low even after recalculation
    memory = make_memory("Old fact", days_old=300, access_count=0)
    memory.metadata.superseded_by = "newer_memory_id"
    inject_memory(memory_store, memory)

    # Run prune cycle
    report = await orchestrator.run_prune_cycle(dry_run=False)

    # Should be soft-deleted
    assert report.memories_pruned >= 1

    # Should still exist when including deleted
    all_memories = memory_store.get_all_memories(include_deleted=True)
    assert len(all_memories) == 1
    assert all_memories[0].metadata.is_deleted is True

    # But not in active memories
    active_memories = memory_store.get_all_memories(include_deleted=False)
    assert len(active_memories) == 0


@pytest.mark.asyncio
async def test_empty_store_prune_cycle(memory_store, mock_llm_client, test_settings, tmp_path):
    """Prune cycle should handle empty memory store gracefully"""
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Run prune on empty store
    report = await orchestrator.run_prune_cycle(dry_run=False)

    assert report.memories_scanned == 0
    assert report.scores_updated == 0
    assert report.conflicts_found == 0
    assert report.memories_pruned == 0


@pytest.mark.asyncio
async def test_get_latest_report(memory_store, mock_llm_client, test_settings, tmp_path):
    """Test retrieving the latest prune report"""
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Initially no reports
    assert orchestrator.get_latest_report() is None

    # Run a cycle
    report1 = await orchestrator.run_prune_cycle(dry_run=False)

    # Should get the report back
    latest = orchestrator.get_latest_report()
    assert latest is not None
    assert latest.cycle_id == report1.cycle_id

    # Run another cycle
    import time
    time.sleep(0.01)  # Small delay to ensure different timestamps
    report2 = await orchestrator.run_prune_cycle(dry_run=False)

    # Latest should be the second one
    latest = orchestrator.get_latest_report()
    assert latest.cycle_id == report2.cycle_id


@pytest.mark.asyncio
async def test_prune_updates_decay_scores(memory_store, mock_llm_client, test_settings, tmp_path):
    """Prune cycle should recalculate decay scores"""
    prune_logs_dir = tmp_path / "prune_logs"
    prune_logs_dir.mkdir()

    orchestrator = PruneOrchestrator(
        settings=test_settings,
        collection_name=memory_store.collection_name,
        prune_logs_dir=str(prune_logs_dir),
    )

    # Create memories with different ages
    mem1 = make_memory("Recent", days_old=1)
    mem2 = make_memory("Old", days_old=100)

    mem1.metadata.decay_score = 1.0  # Artificially high
    mem2.metadata.decay_score = 1.0  # Artificially high

    inject_memory(memory_store, mem1)
    inject_memory(memory_store, mem2)

    # Run prune cycle
    report = await orchestrator.run_prune_cycle(dry_run=False)

    assert report.scores_updated >= 1

    # Retrieve and check scores were updated
    retrieved_old = memory_store.get_memory(mem2.metadata.memory_id)
    assert retrieved_old.metadata.decay_score < 1.0  # Should have decayed
