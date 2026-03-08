"""
Prune orchestrator for automatic memory garbage collection.
Runs scheduled cycles to update decay scores, detect conflicts, and prune stale memories.
"""

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from selective_forgetting.core.config import Settings, settings as default_settings
from selective_forgetting.core.models import PruneReport
from selective_forgetting.detection.conflict import ConflictDetector
from selective_forgetting.llm.factory import get_llm_client
from selective_forgetting.scoring.decay import get_prune_action, update_decay_score
from selective_forgetting.storage.chromadb import ChromaDBMemoryStore

logger = logging.getLogger(__name__)


class PruneOrchestrator:
    """
    Orchestrates periodic memory pruning cycles.
    Handles decay score updates, conflict detection, and memory deletion.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        collection_name: str = "memories",
        prune_logs_dir: str = "./prune_logs",
    ):
        """
        Initialize the prune orchestrator.

        Args:
            settings: Application settings (uses default if not provided)
            collection_name: ChromaDB collection name
            prune_logs_dir: Directory to store prune reports
        """
        self.settings = settings or default_settings
        self.store = ChromaDBMemoryStore(self.settings, collection_name=collection_name)
        self.prune_logs_dir = Path(prune_logs_dir)

        # Initialize LLM client and conflict detector
        llm_client = get_llm_client(self.settings)
        self.conflict_detector = ConflictDetector(
            store=self.store,
            settings=self.settings,
            llm_client=llm_client,
        )

        # Create prune logs directory
        self.prune_logs_dir.mkdir(parents=True, exist_ok=True)

        # Initialize scheduler
        self.scheduler = AsyncIOScheduler()
        self.is_running = False

        logger.info("Initialized PruneOrchestrator")

    def start(self) -> None:
        """
        Start the prune orchestrator with scheduled cycles.
        """
        if self.is_running:
            logger.warning("Orchestrator already running")
            return

        # Schedule prune cycles
        self.scheduler.add_job(
            self.run_prune_cycle,
            trigger="interval",
            hours=self.settings.prune_interval_hours,
            id="prune_cycle",
        )

        self.scheduler.start()
        self.is_running = True

        logger.info(
            f"Started prune orchestrator (interval: {self.settings.prune_interval_hours}h)"
        )

    def stop(self) -> None:
        """
        Stop the prune orchestrator.
        """
        if not self.is_running:
            return

        self.scheduler.shutdown(wait=True)
        self.is_running = False

        logger.info("Stopped prune orchestrator")

    async def run_prune_cycle(self, dry_run: bool = False) -> PruneReport:
        """
        Execute a complete prune cycle.

        Steps:
        1. Recalculate decay scores for all memories
        2. Run conflict scan and resolve conflicts
        3. Prune low-score memories based on threshold rules
        4. Generate and save prune report

        Args:
            dry_run: If True, simulate without making changes

        Returns:
            A PruneReport with cycle statistics
        """
        start_time = time.time()
        logger.info(f"{'[DRY RUN] ' if dry_run else ''}Starting prune cycle...")

        # Initialize counters
        memories_scanned = 0
        scores_updated = 0
        conflicts_found = 0
        memories_pruned = 0
        memories_flagged = 0

        try:
            # Step 1: Recalculate decay scores
            logger.info("Step 1: Recalculating decay scores...")
            all_memories = self.store.get_all_memories(include_deleted=False)
            memories_scanned = len(all_memories)

            if memories_scanned == 0:
                logger.info("No memories to process, skipping cycle")
            else:
                for memory in all_memories:
                    old_score = memory.metadata.decay_score
                    new_score = update_decay_score(memory.metadata, self.settings)

                    if abs(new_score - old_score) > 0.001:  # Only count meaningful updates
                        scores_updated += 1

                    if not dry_run:
                        self.store.update_memory(memory)

                logger.info(f"Updated {scores_updated} decay scores")

                # Step 2: Conflict scan
                logger.info("Step 2: Scanning for conflicts...")
                conflicts = await self.conflict_detector.scan_all_conflicts(
                    min_decay_score=0.3,
                )
                conflicts_found = len(conflicts)

                if conflicts_found > 0:
                    logger.info(f"Found {conflicts_found} conflicts, resolving...")
                    for memory_a, memory_b, classification in conflicts:
                        if not dry_run:
                            await self.conflict_detector.resolve_conflict(
                                memory_a, memory_b, classification
                            )

                # Step 3: Prune low-score memories
                logger.info("Step 3: Pruning low-score memories...")

                # Reload memories to get updated metadata from conflict resolution
                if not dry_run:
                    all_memories = self.store.get_all_memories(include_deleted=False)

                for memory in all_memories:
                    action = get_prune_action(
                        memory.metadata,
                        self.settings.prune_threshold,
                    )

                    if action == "keep":
                        continue
                    elif action == "soft_delete":
                        logger.debug(
                            f"Soft-deleting superseded memory {memory.metadata.memory_id[:8]}"
                        )
                        if not dry_run:
                            memory.metadata.mark_deleted()
                            self.store.update_memory(memory)
                        memories_pruned += 1
                    elif action == "flag":
                        logger.info(
                            f"Flagging user-stated memory for review: "
                            f"{memory.metadata.memory_id[:8]} - {memory.metadata.content[:50]}"
                        )
                        memories_flagged += 1
                    elif action == "hard_delete":
                        logger.debug(
                            f"Hard-deleting low-score memory {memory.metadata.memory_id[:8]}"
                        )
                        if not dry_run:
                            self.store.delete_memory(memory.metadata.memory_id)
                        memories_pruned += 1

                logger.info(
                    f"Pruned {memories_pruned} memories, flagged {memories_flagged} for review"
                )

        except Exception as e:
            logger.error(f"Error during prune cycle: {e}", exc_info=True)
            raise

        # Step 4: Generate prune report
        duration = time.time() - start_time
        report = PruneReport(
            duration_seconds=duration,
            memories_scanned=memories_scanned,
            scores_updated=scores_updated,
            conflicts_found=conflicts_found,
            memories_pruned=memories_pruned,
            memories_flagged_for_review=memories_flagged,
        )

        # Save report to disk (even in dry run mode)
        report_path = self.prune_logs_dir / f"{report.cycle_id}.json"
        with open(report_path, "w") as f:
            json.dump(report.model_dump(), f, indent=2)

        logger.info(
            f"{'[DRY RUN] ' if dry_run else ''}Prune cycle completed in {duration:.2f}s\n"
            f"  Scanned: {memories_scanned}\n"
            f"  Scores updated: {scores_updated}\n"
            f"  Conflicts: {conflicts_found}\n"
            f"  Pruned: {memories_pruned}\n"
            f"  Flagged: {memories_flagged}\n"
            f"  Report: {report_path}"
        )

        return report

    def get_latest_report(self) -> Optional[PruneReport]:
        """
        Get the most recent prune report.

        Returns:
            The latest PruneReport if available, None otherwise
        """
        report_files = list(self.prune_logs_dir.glob("*.json"))

        if not report_files:
            return None

        # Sort by modification time, most recent first
        report_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)

        with open(report_files[0], "r") as f:
            data = json.load(f)
            return PruneReport(**data)

    def get_all_reports(self) -> list[PruneReport]:
        """
        Get all prune reports, sorted by started_at descending.

        Returns:
            List of PruneReport objects
        """
        reports = []
        for report_file in self.prune_logs_dir.glob("*.json"):
            with open(report_file, "r") as f:
                data = json.load(f)
                reports.append(PruneReport(**data))

        reports.sort(key=lambda r: r.started_at, reverse=True)
        return reports


async def run_prune_once(
    settings: Optional[Settings] = None,
    dry_run: bool = False,
) -> PruneReport:
    """
    Convenience function to run a single prune cycle without starting the scheduler.

    Args:
        settings: Application settings (uses default if not provided)
        dry_run: If True, simulate without making changes

    Returns:
        A PruneReport with cycle statistics
    """
    orchestrator = PruneOrchestrator(settings=settings)
    return await orchestrator.run_prune_cycle(dry_run=dry_run)
