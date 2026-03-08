"""
Tests for decay scoring functions.
"""

import time

import pytest

from selective_forgetting.core.config import Settings
from selective_forgetting.scoring.decay import (
    calculate_decay_score,
    update_decay_score,
    should_prune,
    get_prune_action,
    calculate_combined_rank,
    estimate_half_life_days,
    estimate_access_saturation,
)
from tests.conftest import make_memory


def test_new_memory_has_high_score():
    """A memory created now with 0 accesses should have decay_score > 0.45"""
    memory = make_memory("New memory", days_old=0, access_count=0)

    score = calculate_decay_score(
        memory.metadata,
        lambda_t=0.01,
        lambda_a=0.3,
        alpha=0.5,
    )

    assert score > 0.45, f"Expected score > 0.45, got {score}"
    # With default params and 0 days old, 0 accesses:
    # time_decay = exp(-0.01 * 0) = 1.0
    # access_decay = 1 - exp(-0.3 * 0) = 0.0
    # score = 0.5 * 1.0 + 0.5 * 0.0 = 0.5
    assert abs(score - 0.5) < 0.01, f"Expected score ~0.5, got {score}"


def test_old_memory_decays():
    """A memory created 180 days ago with 0 accesses should have decay_score < 0.2"""
    memory = make_memory("Old memory", days_old=180, access_count=0)

    score = calculate_decay_score(
        memory.metadata,
        lambda_t=0.01,
        lambda_a=0.3,
        alpha=0.5,
    )

    assert score < 0.2, f"Expected score < 0.2, got {score}"
    # With 180 days old and 0 accesses:
    # time_decay = exp(-0.01 * 180) = exp(-1.8) ≈ 0.165
    # access_decay = 0.0
    # score = 0.5 * 0.165 + 0.5 * 0.0 ≈ 0.083
    assert score < 0.1, f"Expected score < 0.1, got {score}"


def test_frequent_access_resists_decay():
    """A memory created 90 days ago with 20 accesses should have decay_score > 0.5"""
    memory = make_memory("Frequently accessed memory", days_old=90, access_count=20)

    score = calculate_decay_score(
        memory.metadata,
        lambda_t=0.01,
        lambda_a=0.3,
        alpha=0.5,
    )

    assert score > 0.5, f"Expected score > 0.5, got {score}"
    # With 90 days old and 20 accesses:
    # time_decay = exp(-0.01 * 90) = exp(-0.9) ≈ 0.407
    # access_decay = 1 - exp(-0.3 * 20) = 1 - exp(-6) ≈ 0.998
    # score = 0.5 * 0.407 + 0.5 * 0.998 ≈ 0.702
    assert score > 0.6, f"Expected score > 0.6, got {score}"


def test_decay_parameters_are_configurable():
    """Overriding lambda_t=0.1 should produce lower scores than default"""
    memory = make_memory("Test memory", days_old=30, access_count=0)

    # Default decay rate
    score_default = calculate_decay_score(
        memory.metadata,
        lambda_t=0.01,
        lambda_a=0.3,
        alpha=0.5,
    )

    # Faster decay rate (10x faster)
    score_fast = calculate_decay_score(
        memory.metadata,
        lambda_t=0.1,
        lambda_a=0.3,
        alpha=0.5,
    )

    assert score_fast < score_default, (
        f"Expected faster decay to produce lower score: "
        f"{score_fast} < {score_default}"
    )

    # With 30 days old:
    # default: exp(-0.01 * 30) = exp(-0.3) ≈ 0.741
    # fast: exp(-0.1 * 30) = exp(-3) ≈ 0.050
    assert score_default > 0.3, f"Default score should be > 0.3, got {score_default}"
    assert score_fast < 0.1, f"Fast decay score should be < 0.1, got {score_fast}"


def test_update_decay_score():
    """Test the update_decay_score helper function"""
    settings = Settings(
        llm_provider="anthropic",
        llm_api_key="test",
        decay_lambda_t=0.01,
        decay_lambda_a=0.3,
        decay_alpha=0.5,
    )

    memory = make_memory("Test", days_old=10, access_count=5)
    old_score = memory.metadata.decay_score

    new_score = update_decay_score(memory.metadata, settings)

    assert new_score != old_score
    assert memory.metadata.decay_score == new_score
    assert 0.0 <= new_score <= 1.0


def test_should_prune():
    """Test the should_prune function"""
    memory_low = make_memory("Low score", days_old=200, access_count=0)
    memory_low.metadata.decay_score = 0.1

    memory_high = make_memory("High score", days_old=1, access_count=10)
    memory_high.metadata.decay_score = 0.8

    assert should_prune(memory_low.metadata, threshold=0.15) is True
    assert should_prune(memory_high.metadata, threshold=0.15) is False


def test_get_prune_action():
    """Test the get_prune_action function"""
    # Memory above threshold - keep
    memory_keep = make_memory("Keep me", days_old=1)
    memory_keep.metadata.decay_score = 0.8
    assert get_prune_action(memory_keep.metadata, 0.15) == "keep"

    # Superseded memory - soft delete
    memory_superseded = make_memory("Old fact", days_old=100)
    memory_superseded.metadata.decay_score = 0.05
    memory_superseded.metadata.superseded_by = "newer_id"
    assert get_prune_action(memory_superseded.metadata, 0.15) == "soft_delete"

    # User-stated memory below threshold - flag for review
    memory_user = make_memory("User said this", source="user_stated", days_old=150)
    memory_user.metadata.decay_score = 0.05
    assert get_prune_action(memory_user.metadata, 0.15) == "flag"

    # Inferred memory below threshold - hard delete
    memory_inferred = make_memory("Inferred fact", source="inferred", days_old=150)
    memory_inferred.metadata.decay_score = 0.05
    assert get_prune_action(memory_inferred.metadata, 0.15) == "hard_delete"


def test_calculate_combined_rank():
    """Test the combined ranking score calculation"""
    # High similarity, high decay
    rank1 = calculate_combined_rank(similarity=0.9, decay_score=0.8)
    assert rank1 == 0.9 * 0.8
    assert abs(rank1 - 0.72) < 0.001

    # High similarity, low decay (stale)
    rank2 = calculate_combined_rank(similarity=0.9, decay_score=0.2)
    assert rank2 == 0.9 * 0.2
    assert abs(rank2 - 0.18) < 0.001

    # Fresh memory should rank higher than stale one even with lower similarity
    assert rank1 > rank2


def test_estimate_half_life_days():
    """Test half-life estimation"""
    # lambda_t = 0.01 should give ~69 days half-life
    half_life = estimate_half_life_days(lambda_t=0.01)
    assert 68 < half_life < 70, f"Expected ~69 days, got {half_life}"

    # lambda_t = 0.1 should give ~7 days half-life
    half_life_fast = estimate_half_life_days(lambda_t=0.1)
    assert 6 < half_life_fast < 8, f"Expected ~7 days, got {half_life_fast}"


def test_estimate_access_saturation():
    """Test access saturation estimation"""
    # lambda_a = 0.3, 90% saturation should need ~8 accesses
    accesses = estimate_access_saturation(lambda_a=0.3, saturation_level=0.9)
    assert 7 <= accesses <= 9, f"Expected ~8 accesses, got {accesses}"

    # Higher lambda_a should need fewer accesses
    accesses_high = estimate_access_saturation(lambda_a=0.5, saturation_level=0.9)
    assert accesses_high < accesses


def test_access_count_capped():
    """Test that access_count doesn't overflow"""
    memory = make_memory("Test", access_count=9999)

    # Mark accessed once
    memory.metadata.mark_accessed()
    assert memory.metadata.access_count == 10000

    # Should be capped at 10000
    memory.metadata.mark_accessed()
    assert memory.metadata.access_count == 10000
