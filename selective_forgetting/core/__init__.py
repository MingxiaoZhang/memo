"""
Core functionality: config, models, and agent.
"""

from selective_forgetting.core.config import Settings, settings
from selective_forgetting.core.models import (
    Memory,
    MemoryMetadata,
    ConflictClassification,
    PruneReport,
)
from selective_forgetting.core.agent import SelectiveForgettingAgent

__all__ = [
    "Settings",
    "settings",
    "Memory",
    "MemoryMetadata",
    "ConflictClassification",
    "PruneReport",
    "SelectiveForgettingAgent",
]
