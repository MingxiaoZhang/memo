"""
Selective Forgetting Engine
Memory Decay & Pruning for Long-Lived AI Agents
"""

from selective_forgetting.core import (
    Settings,
    settings,
    Memory,
    MemoryMetadata,
    SelectiveForgettingAgent,
)
from selective_forgetting.orchestration import PruneOrchestrator, run_prune_once

__version__ = "0.1.0"

__all__ = [
    "SelectiveForgettingAgent",
    "Settings",
    "settings",
    "Memory",
    "MemoryMetadata",
    "PruneOrchestrator",
    "run_prune_once",
]
