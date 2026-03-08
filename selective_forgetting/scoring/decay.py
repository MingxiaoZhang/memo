"""
Decay scoring functions for memory weighting.
Implements time-based and access-based decay algorithms.
"""

import math
import time
from typing import Optional

from selective_forgetting.core.config import Settings
from selective_forgetting.core.models import MemoryMetadata


def calculate_decay_score(
    metadata: MemoryMetadata,
    lambda_t: float = 0.01,
    lambda_a: float = 0.3,
    alpha: float = 0.5,
    current_time: Optional[float] = None,
) -> float:
    """
    Calculate the combined decay score for a memory.

    The decay score combines two components:
    - Time decay: How long ago was the memory created?
    - Access decay: How frequently has it been retrieved?

    Formula:
        time_decay = exp(-lambda_t * days_since_created)
        access_decay = 1 - exp(-lambda_a * access_count)
        decay_score = alpha * time_decay + (1 - alpha) * access_decay

    Args:
        metadata: Memory metadata containing timestamps and access count
        lambda_t: Time decay rate (default 0.01, half-life ~69 days)
        lambda_a: Access decay rate (default 0.3, diminishing returns after ~10 accesses)
        alpha: Weight between time and access (default 0.5)
        current_time: Override current time (for testing)

    Returns:
        Decay score between 0.0 (dead) and 1.0 (fully alive)
    """
    if current_time is None:
        current_time = time.time()

    # Calculate days since creation
    age_seconds = current_time - metadata.created_at
    age_days = age_seconds / 86400.0  # Convert to days

    # Time decay component: exponential decay based on age
    time_decay = math.exp(-lambda_t * age_days)

    # Access decay component: diminishing returns on access count
    # Higher access_count increases the score (resists decay)
    access_decay = 1.0 - math.exp(-lambda_a * metadata.access_count)

    # Combined score: weighted average
    combined_score = alpha * time_decay + (1.0 - alpha) * access_decay

    # Clamp to [0.0, 1.0]
    return max(0.0, min(1.0, combined_score))


def update_decay_score(
    metadata: MemoryMetadata,
    settings: Settings,
    current_time: Optional[float] = None,
) -> float:
    """
    Update a memory's decay score based on current settings.

    This is a convenience function that uses settings from the config
    and updates the metadata in place.

    Args:
        metadata: Memory metadata to update
        settings: Application settings
        current_time: Override current time (for testing)

    Returns:
        The new decay score
    """
    new_score = calculate_decay_score(
        metadata=metadata,
        lambda_t=settings.decay_lambda_t,
        lambda_a=settings.decay_lambda_a,
        alpha=settings.decay_alpha,
        current_time=current_time,
    )

    metadata.decay_score = new_score
    return new_score


def should_prune(metadata: MemoryMetadata, threshold: float) -> bool:
    """
    Determine if a memory should be pruned based on its decay score.

    Args:
        metadata: Memory metadata
        threshold: Minimum decay score to retain

    Returns:
        True if the memory should be pruned, False otherwise
    """
    return metadata.decay_score < threshold


def get_prune_action(
    metadata: MemoryMetadata,
    threshold: float,
) -> str:
    """
    Determine the appropriate prune action for a memory.

    Actions:
    - "keep": Memory is above threshold, keep it
    - "soft_delete": Memory has been superseded, soft-delete it
    - "flag": User-stated memory below threshold, flag for human review
    - "hard_delete": Memory below threshold, permanently delete it

    Args:
        metadata: Memory metadata
        threshold: Minimum decay score to retain

    Returns:
        One of: "keep", "soft_delete", "flag", "hard_delete"
    """
    # Keep memories above threshold
    if metadata.decay_score >= threshold:
        return "keep"

    # Soft-delete superseded memories
    if metadata.superseded_by is not None:
        return "soft_delete"

    # Flag user-stated memories for human review (never auto-delete)
    if metadata.source == "user_stated":
        return "flag"

    # Hard-delete everything else
    return "hard_delete"


def calculate_combined_rank(similarity: float, decay_score: float) -> float:
    """
    Calculate a combined ranking score for memory retrieval.

    This combines semantic similarity with decay score to prioritize
    fresh, relevant memories over stale ones.

    Args:
        similarity: Cosine similarity score (0.0 to 1.0)
        decay_score: Memory decay score (0.0 to 1.0)

    Returns:
        Combined ranking score (0.0 to 1.0)
    """
    return similarity * decay_score


def estimate_half_life_days(lambda_t: float) -> float:
    """
    Estimate the half-life in days for a given time decay rate.

    Half-life is the time it takes for the time_decay component
    to reach 0.5.

    Formula: half_life = ln(2) / lambda_t

    Args:
        lambda_t: Time decay rate

    Returns:
        Half-life in days
    """
    return math.log(2) / lambda_t


def estimate_access_saturation(lambda_a: float, saturation_level: float = 0.9) -> int:
    """
    Estimate how many accesses needed to reach a saturation level.

    Args:
        lambda_a: Access decay rate
        saturation_level: Target saturation (default 0.9 = 90%)

    Returns:
        Number of accesses needed
    """
    # access_decay = 1 - exp(-lambda_a * access_count)
    # saturation_level = 1 - exp(-lambda_a * n)
    # exp(-lambda_a * n) = 1 - saturation_level
    # -lambda_a * n = ln(1 - saturation_level)
    # n = -ln(1 - saturation_level) / lambda_a
    return int(math.ceil(-math.log(1 - saturation_level) / lambda_a))
