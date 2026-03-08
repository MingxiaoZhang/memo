"""
Command-line interface for manual memory inspection and management.
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from typing import Optional

from selective_forgetting.core.agent import SelectiveForgettingAgent
from selective_forgetting.core.config import settings
from selective_forgetting.orchestration.pruner import run_prune_once

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def format_memory(memory, include_metadata: bool = True) -> str:
    """Format a memory for display."""
    meta = memory.metadata
    created = datetime.fromtimestamp(meta.created_at).strftime("%Y-%m-%d %H:%M:%S")
    accessed = datetime.fromtimestamp(meta.last_accessed_at).strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"ID: {meta.memory_id}",
        f"Content: {meta.content}",
        f"Decay Score: {meta.decay_score:.3f}",
        f"Source: {meta.source}",
        f"Confidence: {meta.confidence:.2f}",
    ]

    if include_metadata:
        lines.extend([
            f"Created: {created}",
            f"Last Accessed: {accessed}",
            f"Access Count: {meta.access_count}",
            f"Tags: {', '.join(meta.tags) if meta.tags else 'None'}",
            f"Superseded By: {meta.superseded_by or 'None'}",
            f"Deleted: {meta.is_deleted}",
        ])

    return "\n".join(lines)


def cmd_inspect(args):
    """Inspect a specific memory by ID."""
    agent = SelectiveForgettingAgent()
    memory = agent.get_memory(args.memory_id)

    if memory is None:
        print(f"Error: Memory {args.memory_id} not found")
        return 1

    print(format_memory(memory, include_metadata=True))
    return 0


def cmd_list(args):
    """List all memories above a decay threshold."""
    agent = SelectiveForgettingAgent()
    memories = agent.get_all_memories(
        include_deleted=args.include_deleted,
        min_decay_score=args.min_score,
    )

    if not memories:
        print("No memories found matching criteria")
        return 0

    # Sort by decay score descending
    memories.sort(key=lambda m: m.metadata.decay_score, reverse=True)

    print(f"Found {len(memories)} memories:\n")
    for i, memory in enumerate(memories, 1):
        print(f"[{i}] {format_memory(memory, include_metadata=False)}")
        print("-" * 80)

    return 0


async def cmd_prune_async(args):
    """Run a prune cycle (with async support)."""
    try:
        report = await run_prune_once(dry_run=args.dry_run)

        print("\nPrune Cycle Report")
        print("=" * 80)
        print(f"Cycle ID: {report.cycle_id}")
        print(f"Duration: {report.duration_seconds:.2f}s")
        print(f"Memories Scanned: {report.memories_scanned}")
        print(f"Scores Updated: {report.scores_updated}")
        print(f"Conflicts Found: {report.conflicts_found}")
        print(f"Memories Pruned: {report.memories_pruned}")
        print(f"Flagged for Review: {report.memories_flagged_for_review}")

        if args.dry_run:
            print("\n[DRY RUN] No changes were made")

        return 0

    except Exception as e:
        logger.error(f"Prune cycle failed: {e}", exc_info=True)
        return 1


def cmd_prune(args):
    """Run a prune cycle."""
    return asyncio.run(cmd_prune_async(args))


async def cmd_remember_async(args):
    """Store a new memory (with async support)."""
    try:
        agent = SelectiveForgettingAgent()

        # Parse tags if provided
        tags = []
        if args.tags:
            tags = [t.strip() for t in args.tags.split(",")]

        memory_id = await agent.remember(
            content=args.text,
            source=args.source,
            tags=tags,
            confidence=args.confidence,
        )

        print(f"Memory stored successfully!")
        print(f"ID: {memory_id}")

        return 0

    except Exception as e:
        logger.error(f"Failed to store memory: {e}", exc_info=True)
        return 1


def cmd_remember(args):
    """Store a new memory."""
    return asyncio.run(cmd_remember_async(args))


def cmd_stats(args):
    """Show memory store statistics."""
    agent = SelectiveForgettingAgent()

    total = agent.count_memories(include_deleted=True)
    active = agent.count_memories(include_deleted=False)
    deleted = total - active

    all_memories = agent.get_all_memories(include_deleted=False)

    if all_memories:
        avg_score = sum(m.metadata.decay_score for m in all_memories) / len(all_memories)
        high_score = sum(1 for m in all_memories if m.metadata.decay_score >= 0.7)
        medium_score = sum(1 for m in all_memories if 0.3 <= m.metadata.decay_score < 0.7)
        low_score = sum(1 for m in all_memories if m.metadata.decay_score < 0.3)
    else:
        avg_score = 0.0
        high_score = medium_score = low_score = 0

    print("Memory Store Statistics")
    print("=" * 80)
    print(f"Total Memories: {total}")
    print(f"Active Memories: {active}")
    print(f"Deleted Memories: {deleted}")
    print(f"\nDecay Score Distribution:")
    print(f"  High (≥0.7): {high_score}")
    print(f"  Medium (0.3-0.7): {medium_score}")
    print(f"  Low (<0.3): {low_score}")
    print(f"  Average: {avg_score:.3f}")

    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Selective Forgetting Engine - Memory Management CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Inspect command
    parser_inspect = subparsers.add_parser(
        "inspect",
        help="Inspect a specific memory by ID",
    )
    parser_inspect.add_argument("memory_id", help="Memory ID to inspect")
    parser_inspect.set_defaults(func=cmd_inspect)

    # List command
    parser_list = subparsers.add_parser(
        "list",
        help="List all memories above a decay threshold",
    )
    parser_list.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Minimum decay score (default: 0.0)",
    )
    parser_list.add_argument(
        "--include-deleted",
        action="store_true",
        help="Include soft-deleted memories",
    )
    parser_list.set_defaults(func=cmd_list)

    # Prune command
    parser_prune = subparsers.add_parser(
        "prune",
        help="Run a prune cycle",
    )
    parser_prune.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate prune cycle without making changes",
    )
    parser_prune.set_defaults(func=cmd_prune)

    # Remember command
    parser_remember = subparsers.add_parser(
        "remember",
        help="Manually store a new memory",
    )
    parser_remember.add_argument("text", help="Memory text to store")
    parser_remember.add_argument(
        "--source",
        choices=["user_stated", "inferred", "system"],
        default="user_stated",
        help="Memory source (default: user_stated)",
    )
    parser_remember.add_argument(
        "--tags",
        help="Comma-separated tags",
    )
    parser_remember.add_argument(
        "--confidence",
        type=float,
        help="Confidence override (0.0-1.0)",
    )
    parser_remember.set_defaults(func=cmd_remember)

    # Stats command
    parser_stats = subparsers.add_parser(
        "stats",
        help="Show memory store statistics",
    )
    parser_stats.set_defaults(func=cmd_stats)

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Run the command
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
