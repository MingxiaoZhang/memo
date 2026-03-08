"""
Integration test fixtures for testing with real dependencies.

These fixtures use real LLM APIs, ChromaDB, and schedulers.
Tests using these fixtures should be marked with @pytest.mark.integration.
"""

import os
import gc
import shutil
import pytest
from pathlib import Path

from selective_forgetting import SelectiveForgettingAgent, Settings
from selective_forgetting.orchestration.pruner import PruneOrchestrator
from selective_forgetting.llm.factory import get_llm_client


# Skip integration tests if no API key configured
skip_if_no_api_key = pytest.mark.skipif(
    not os.getenv("LLM_API_KEY") and not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"),
    reason="No LLM API key set - skipping integration tests"
)


@pytest.fixture(scope="session")
def integration_settings():
    """
    Load settings from .env.test.local or .env.test.ci.

    This fixture tries to load environment-specific settings:
    1. .env.test.local - for local development (gitignored)
    2. .env.test.ci - for CI/CD environment (committed)
    3. Falls back to default settings if neither exists
    """
    print("\n[FIXTURE SESSION] integration_settings starting...")
    from dotenv import load_dotenv

    # Try local first, fall back to CI
    if Path(".env.test.local").exists():
        print("[FIXTURE SESSION] Loading .env.test.local")
        load_dotenv(".env.test.local", override=True)
    elif Path(".env.test.ci").exists():
        print("[FIXTURE SESSION] Loading .env.test.ci")
        load_dotenv(".env.test.ci", override=True)
    else:
        print("[FIXTURE SESSION] No .env file found, using defaults")

    # Create settings from environment
    print("[FIXTURE SESSION] Creating Settings object...")
    settings = Settings()
    print(f"[FIXTURE SESSION] Settings created: provider={settings.llm_provider}, model={settings.llm_model}")
    return settings


@pytest.fixture
def integration_agent(integration_settings, tmp_path):
    """
    Create agent with real LLM and persistent ChromaDB.

    Each test gets its own isolated ChromaDB instance in tmp_path.
    The agent is automatically cleaned up after the test.

    Args:
        integration_settings: Session-scoped settings
        tmp_path: Pytest's temporary directory fixture

    Yields:
        SelectiveForgettingAgent configured for integration testing
    """
    print(f"\n[FIXTURE] Starting integration_agent setup...")
    print(f"[FIXTURE] tmp_path: {tmp_path}")

    # Use tmp_path for isolated ChromaDB per test
    settings = integration_settings.model_copy(update={
        "chroma_persist_dir": str(tmp_path / "chroma_db")
    })
    print(f"[FIXTURE] ChromaDB dir: {settings.chroma_persist_dir}")

    print(f"[FIXTURE] Creating SelectiveForgettingAgent...")
    agent = SelectiveForgettingAgent(settings=settings)
    print(f"[FIXTURE] Agent created successfully")

    yield agent

    print(f"[FIXTURE] Teardown starting...")
    # Clean up agent resources
    try:
        # Close ChromaDB client connection to release resources
        if hasattr(agent.store, '_client') and agent.store._client:
            print(f"[FIXTURE] Closing ChromaDB client...")
            # Don't call reset() as it can hang - just release the client
            del agent.store._client
            agent.store._client = None

        # Clear any references to help garbage collection
        del agent

        # Force garbage collection to free memory
        gc.collect()

    except Exception as e:
        print(f"[FIXTURE] Warning during cleanup: {e}")

    # tmp_path handles directory deletion automatically
    print(f"[FIXTURE] Teardown complete")


@pytest.fixture
def real_llm_client(integration_settings):
    """
    Real LLM client for testing providers.

    This fixture provides a real LLM client (Anthropic, OpenAI, Ollama, etc.)
    based on the LLM_PROVIDER setting in the environment.

    Args:
        integration_settings: Session-scoped settings

    Returns:
        LLMClient instance for the configured provider
    """
    return get_llm_client(integration_settings)


@pytest.fixture
def integration_orchestrator(integration_settings, tmp_path):
    """
    Real pruner orchestrator for testing cycles.

    Creates a PruneOrchestrator with real dependencies:
    - Real LLM client for conflict detection
    - Real ChromaDB for storage
    - Real scheduler (but with interval set to 999 hours to prevent auto-runs)

    Args:
        integration_settings: Session-scoped settings
        tmp_path: Pytest's temporary directory fixture

    Returns:
        PruneOrchestrator configured for integration testing
    """
    settings = integration_settings.model_copy(update={
        "chroma_persist_dir": str(tmp_path / "chroma_db"),
        "prune_interval_hours": 999,  # Don't run automatically
    })

    return PruneOrchestrator(
        settings=settings,
        prune_logs_dir=str(tmp_path / "prune_logs")
    )


@pytest.fixture
def sample_memories():
    """
    Load sample memories from fixtures for testing.

    Returns:
        Dictionary with sample memory data for different scenarios
    """
    import json
    fixtures_path = Path(__file__).parent.parent / "fixtures" / "sample_memories.json"

    if fixtures_path.exists():
        with open(fixtures_path, "r") as f:
            return json.load(f)

    # Return default samples if file doesn't exist
    return {
        "user_preferences": [
            {"content": "User prefers dark mode", "source": "user_stated", "confidence": 0.95},
            {"content": "User likes Python programming", "source": "inferred", "confidence": 0.8}
        ],
        "contradictions": [
            {"content": "I live in London", "timestamp": "2024-01-01"},
            {"content": "I moved to Berlin last week", "timestamp": "2024-06-01"}
        ],
        "duplicates": [
            {"content": "API key is sk-12345", "confidence": 0.6},
            {"content": "API key is sk-12345", "confidence": 0.95}
        ]
    }


@pytest.fixture(scope="session", autouse=True)
def cleanup_session():
    """
    Session-level fixture that runs cleanup after all tests complete.

    This fixture automatically:
    - Cleans up pytest temp directories
    - Removes any leftover ChromaDB directories
    - Clears Python cache files
    """
    # Setup (before tests)
    yield

    # Teardown (after all tests)
    print("\n[SESSION CLEANUP] Starting post-test cleanup...")

    # Clean up pytest temp directories
    try:
        import tempfile
        temp_base = Path(tempfile.gettempdir())
        pytest_dirs = list(temp_base.glob("pytest-of-*"))

        for pytest_dir in pytest_dirs:
            try:
                if pytest_dir.exists():
                    shutil.rmtree(pytest_dir)
                    print(f"[SESSION CLEANUP] Removed {pytest_dir}")
            except Exception as e:
                print(f"[SESSION CLEANUP] Could not remove {pytest_dir}: {e}")

    except Exception as e:
        print(f"[SESSION CLEANUP] Error cleaning pytest temp dirs: {e}")

    # Clean up any ChromaDB directories in project root
    try:
        project_root = Path(__file__).parent.parent.parent
        chroma_dirs = [
            project_root / ":memory:",
            project_root / "chroma_db",
            project_root / "test_chroma_db"
        ]

        for chroma_dir in chroma_dirs:
            try:
                if chroma_dir.exists() and chroma_dir.is_dir():
                    shutil.rmtree(chroma_dir)
                    print(f"[SESSION CLEANUP] Removed {chroma_dir}")
            except Exception as e:
                print(f"[SESSION CLEANUP] Could not remove {chroma_dir}: {e}")

    except Exception as e:
        print(f"[SESSION CLEANUP] Error cleaning ChromaDB dirs: {e}")

    # Clean up Python cache files
    try:
        project_root = Path(__file__).parent.parent.parent
        cache_dirs = list(project_root.rglob("__pycache__"))

        for cache_dir in cache_dirs:
            try:
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
            except Exception as e:
                pass  # Silent fail for cache cleanup

        # Clean .pyc files
        pyc_files = list(project_root.rglob("*.pyc"))
        for pyc_file in pyc_files:
            try:
                pyc_file.unlink()
            except Exception as e:
                pass  # Silent fail

        print(f"[SESSION CLEANUP] Cleaned {len(cache_dirs)} cache directories")

    except Exception as e:
        print(f"[SESSION CLEANUP] Error cleaning cache: {e}")

    # Force final garbage collection
    gc.collect()
    print("[SESSION CLEANUP] Cleanup complete")


def pytest_sessionfinish(session, exitstatus):
    """
    Hook that runs after all tests complete and results are reported.

    This provides an additional cleanup opportunity after pytest's
    built-in cleanup has run.
    """
    print("\n[PYTEST HOOK] Session finished, performing final cleanup...")

    # One more garbage collection pass
    gc.collect()

    print("[PYTEST HOOK] Final cleanup complete")
