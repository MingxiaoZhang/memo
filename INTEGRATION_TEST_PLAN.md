# Integration Test Environment Setup Plan

## Overview

This plan outlines the setup of a comprehensive integration test environment for the Selective Forgetting Engine. Integration tests verify that all components work together correctly with real dependencies (LLM APIs, ChromaDB, schedulers).

---

## 1. Test Environment Architecture

### 1.1 Test Levels

```
Unit Tests (existing)
├── Mock all external dependencies
├── Fast execution (< 10s)
└── Run on every commit

Integration Tests (new)
├── Use real ChromaDB (persistent)
├── Use real LLM APIs (with rate limiting)
├── Test component interactions
└── Run before releases

End-to-End Tests (new)
├── Full workflow scenarios
├── Real-world usage patterns
└── Run nightly or on-demand
```

### 1.2 Directory Structure

```
tests/
├── __init__.py
├── conftest.py                    # Shared fixtures (unit tests)
├── core/                          # Unit tests
├── scoring/
├── detection/
├── storage/
├── orchestration/
│
├── integration/                   # NEW: Integration tests
│   ├── __init__.py
│   ├── conftest.py               # Integration fixtures
│   ├── test_llm_providers.py    # Real LLM API tests
│   ├── test_agent_workflows.py  # End-to-end agent tests
│   ├── test_pruner_cycles.py    # Real pruner orchestrator
│   └── test_memory_lifecycle.py # Complete memory lifecycle
│
└── fixtures/                      # NEW: Test data
    ├── sample_memories.json
    └── conflict_scenarios.json
```

---

## 2. Configuration Management

### 2.1 Environment Files

Create separate config files for different test environments:

```bash
# .env.test.local - Local integration testing (gitignored)
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434
CHROMA_PERSIST_DIR=./test_chroma_db
PRUNE_INTERVAL_HOURS=999  # Don't run automatically

# .env.test.ci - CI/CD environment (committed)
# Use Groq for FREE tier testing (14,400 req/day)
LLM_PROVIDER=groq
LLM_API_KEY=${GROQ_API_KEY}  # From CI secrets (free at console.groq.com)
LLM_MODEL=llama-3.3-70b-versatile
CHROMA_PERSIST_DIR=/tmp/test_chroma_db
PRUNE_INTERVAL_HOURS=999

# Alternative (paid): Use Anthropic
# LLM_PROVIDER=anthropic
# LLM_API_KEY=${ANTHROPIC_API_KEY}
# LLM_MODEL=claude-3-haiku-20240307

# .env.test.nightly - Nightly comprehensive tests
LLM_PROVIDER=anthropic
LLM_API_KEY=${ANTHROPIC_API_KEY}
LLM_MODEL=claude-sonnet-4-20250514  # Full model
CHROMA_PERSIST_DIR=/tmp/nightly_chroma_db
```

### 2.2 Pytest Configuration

Update `pyproject.toml`:

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
python_files = ["test_*.py"]

# Markers for different test types
markers = [
    "unit: Fast unit tests with mocked dependencies",
    "integration: Integration tests with real dependencies",
    "e2e: End-to-end workflow tests",
    "slow: Tests that take > 10 seconds",
    "llm: Tests that call real LLM APIs (costs money)",
]

# Different test commands
addopts = "--strict-markers"
```

---

## 3. Integration Test Fixtures

### 3.1 Integration conftest.py

Create `tests/integration/conftest.py`:

```python
import os
import pytest
from pathlib import Path
from selective_forgetting import SelectiveForgettingAgent, Settings
from selective_forgetting.orchestration import PruneOrchestrator
from selective_forgetting.llm import get_llm_client

# Skip integration tests if no API key configured
skip_if_no_api_key = pytest.mark.skipif(
    not os.getenv("LLM_API_KEY"),
    reason="LLM_API_KEY not set - skipping integration tests"
)

@pytest.fixture(scope="session")
def integration_settings():
    """Load settings from .env.test.local or .env.test.ci"""
    from dotenv import load_dotenv

    # Try local first, fall back to CI
    if Path(".env.test.local").exists():
        load_dotenv(".env.test.local")
    else:
        load_dotenv(".env.test.ci")

    return Settings()

@pytest.fixture
def integration_agent(integration_settings, tmp_path):
    """Create agent with real LLM and persistent ChromaDB"""
    # Use tmp_path for isolated ChromaDB per test
    settings = integration_settings.model_copy(update={
        "chroma_persist_dir": str(tmp_path / "chroma_db")
    })

    agent = SelectiveForgettingAgent(settings=settings)
    yield agent

    # Cleanup
    agent.reset()

@pytest.fixture
def real_llm_client(integration_settings):
    """Real LLM client for testing providers"""
    return get_llm_client(integration_settings)

@pytest.fixture
def integration_orchestrator(integration_settings, tmp_path):
    """Real pruner orchestrator for testing cycles"""
    settings = integration_settings.model_copy(update={
        "chroma_persist_dir": str(tmp_path / "chroma_db"),
        "prune_interval_hours": 999,  # Don't run automatically
    })

    return PruneOrchestrator(
        settings=settings,
        prune_logs_dir=str(tmp_path / "prune_logs")
    )
```

---

## 4. Integration Test Suites

### 4.1 LLM Provider Tests

**File:** `tests/integration/test_llm_providers.py`

**Purpose:** Verify each LLM provider works correctly

```python
@pytest.mark.integration
@pytest.mark.llm
class TestLLMProviders:

    @pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), ...)
    async def test_anthropic_conflict_detection(self):
        """Test real Anthropic API for conflict detection"""

    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), ...)
    async def test_openai_conflict_detection(self):
        """Test real OpenAI API for conflict detection"""

    async def test_ollama_conflict_detection(self):
        """Test local Ollama for conflict detection"""
```

### 4.2 Agent Workflow Tests

**File:** `tests/integration/test_agent_workflows.py`

**Purpose:** Test complete agent workflows end-to-end

```python
@pytest.mark.integration
class TestAgentWorkflows:

    async def test_remember_recall_lifecycle(self, integration_agent):
        """Test complete remember -> recall workflow"""

    async def test_conflict_resolution_workflow(self, integration_agent):
        """Test conflict detection and resolution with real LLM"""

    async def test_memory_decay_over_time(self, integration_agent):
        """Test decay scoring with real time-based queries"""

    async def test_concurrent_operations(self, integration_agent):
        """Test concurrent remember/recall operations"""
```

### 4.3 Pruner Integration Tests

**File:** `tests/integration/test_pruner_cycles.py`

**Purpose:** Test pruner orchestrator with real components

```python
@pytest.mark.integration
@pytest.mark.slow
class TestPrunerIntegration:

    async def test_full_prune_cycle_with_conflicts(self, integration_orchestrator):
        """Test complete prune cycle with real conflict detection"""

    async def test_scheduler_lifecycle(self, integration_orchestrator):
        """Test starting/stopping background scheduler"""

    async def test_large_memory_set_pruning(self, integration_orchestrator):
        """Test pruning with 1000+ memories"""
```

### 4.4 Memory Lifecycle Tests

**File:** `tests/integration/test_memory_lifecycle.py`

**Purpose:** Test complete memory lifecycle scenarios

```python
@pytest.mark.e2e
class TestMemoryLifecycle:

    async def test_user_preference_updates(self, integration_agent):
        """Simulate user changing preferences over time"""
        # Day 1: User prefers light mode
        # Day 30: User switches to dark mode
        # Verify old preference is superseded

    async def test_knowledge_base_evolution(self, integration_agent):
        """Simulate evolving knowledge base"""
        # Add facts over simulated time
        # Verify old facts decay properly
        # Verify conflicts are detected and resolved
```

---

## 5. Test Data Fixtures

### 5.1 Sample Memories

**File:** `tests/fixtures/sample_memories.json`

```json
{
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
```

### 5.2 Helper Functions

```python
# tests/integration/helpers.py

def load_sample_memories(category: str):
    """Load sample memories from fixtures"""

async def populate_agent_with_samples(agent, count: int = 100):
    """Populate agent with realistic sample data"""

def simulate_time_passage(days: int):
    """Helper to simulate time passage for testing"""
```

---

## 6. CI/CD Integration

### 6.1 GitHub Actions Workflow

**File:** `.github/workflows/test.yml`

```yaml
name: Tests

on: [push, pull_request]

jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install -e ".[dev]"

      - name: Run unit tests
        run: |
          pytest tests/ -m "not integration and not e2e" -v

  integration-tests:
    runs-on: ubuntu-latest
    # Only run on main branch or with [integration] in commit message
    if: github.ref == 'refs/heads/main' || contains(github.event.head_commit.message, '[integration]')

    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install -e ".[dev]"

      - name: Run integration tests with Groq (FREE)
        env:
          LLM_API_KEY: ${{ secrets.GROQ_API_KEY }}
          LLM_PROVIDER: groq
          LLM_MODEL: llama-3.3-70b-versatile
        run: |
          pytest tests/integration/ -m integration -v

      # Alternative: Use Anthropic (paid)
      # - name: Run integration tests
      #   env:
      #     LLM_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      #     LLM_PROVIDER: anthropic
      #     LLM_MODEL: claude-3-haiku-20240307
      #   run: |
      #     pytest tests/integration/ -m "integration and not llm" -v

  nightly-comprehensive:
    runs-on: ubuntu-latest
    # Run daily at 2 AM UTC
    schedule:
      - cron: '0 2 * * *'

    steps:
      - name: Run all tests including LLM calls
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        run: |
          pytest tests/ -v --cov=selective_forgetting
```

---

## 7. Local Development Workflow

### 7.1 Setup Script

**File:** `scripts/setup_integration_tests.sh`

```bash
#!/bin/bash
# Setup local integration test environment

echo "Setting up integration test environment..."

# 1. Install Ollama (for local LLM testing)
if ! command -v ollama &> /dev/null; then
    echo "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

# 2. Pull test model
echo "Pulling llama3.1 model..."
ollama pull llama3.1

# 3. Create local test env file
if [ ! -f .env.test.local ]; then
    echo "Creating .env.test.local..."
    cat > .env.test.local << EOF
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434
CHROMA_PERSIST_DIR=./test_chroma_db
PRUNE_INTERVAL_HOURS=999
DECAY_LAMBDA_T=0.01
DECAY_LAMBDA_A=0.3
DECAY_ALPHA=0.5
PRUNE_THRESHOLD=0.15
CONFLICT_SIMILARITY_THRESHOLD=0.75
AUDIT_WINDOW_DAYS=30
EOF
fi

echo "✅ Integration test environment ready!"
echo "Run: pytest tests/integration/ -v"
```

### 7.2 Test Commands

```bash
# Run only unit tests (fast)
pytest tests/ -m "not integration and not e2e" -v

# Run integration tests (requires setup)
pytest tests/integration/ -m integration -v

# Run integration tests excluding LLM calls
pytest tests/integration/ -m "integration and not llm" -v

# Run end-to-end tests
pytest tests/integration/ -m e2e -v

# Run all tests with coverage
pytest tests/ -v --cov=selective_forgetting --cov-report=html

# Run specific integration test
pytest tests/integration/test_agent_workflows.py::test_remember_recall_lifecycle -v
```

---

## 8. Performance and Load Testing

### 8.1 Load Test Suite

**File:** `tests/integration/test_performance.py`

```python
@pytest.mark.integration
@pytest.mark.slow
class TestPerformance:

    async def test_bulk_insert_performance(self, integration_agent):
        """Test inserting 10,000 memories"""
        # Measure time and memory usage

    async def test_query_performance_at_scale(self, integration_agent):
        """Test query performance with large dataset"""

    async def test_prune_cycle_performance(self, integration_orchestrator):
        """Test prune cycle with 10,000+ memories"""
```

---

## 9. Monitoring and Observability

### 9.1 Test Metrics

Track and report:
- Test execution time
- LLM API costs (estimate)
- Memory usage
- ChromaDB size growth
- Test failure rates

### 9.2 Dashboard

Create a simple dashboard to track:
- Unit test pass rate: Target 100%
- Integration test pass rate: Target > 95%
- Average test execution time
- Monthly LLM API costs for testing

---

## 10. Implementation Checklist

### Phase 1: Foundation (Week 1)
- [ ] Create `tests/integration/` directory structure
- [ ] Set up integration `conftest.py` with fixtures
- [ ] Create `.env.test.local` and `.env.test.ci` templates
- [ ] Update `pyproject.toml` with test markers
- [ ] Create setup script for local development

### Phase 2: Core Integration Tests (Week 2)
- [ ] Implement LLM provider integration tests
- [ ] Implement agent workflow tests
- [ ] Create sample test data fixtures
- [ ] Add helper functions for test data

### Phase 3: Advanced Tests (Week 3)
- [ ] Implement pruner orchestrator tests
- [ ] Implement memory lifecycle tests
- [ ] Add performance/load tests
- [ ] Document all integration tests

### Phase 4: CI/CD (Week 4)
- [ ] Set up GitHub Actions workflows
- [ ] Configure secret management
- [ ] Set up nightly test runs
- [ ] Create test coverage reports
- [ ] Document CI/CD process

---

## 11. Cost Management

### 11.1 LLM API Cost Estimates

**Development:**
- Use Ollama (free, local) for local testing
- Estimated cost: **$0/month**

**CI/CD (Recommended FREE setup):**
- Use **Groq** (free tier) for integration tests
- Free tier: 14,400 requests/day
- Typical usage: ~100 tests/day = ~500 LLM calls/day
- Estimated cost: **$0/month** (well within free tier limits)

**CI/CD (Paid alternative):**
- Use Claude Haiku for integration tests
- Estimated: 50 tests/day × $0.01 = $0.50/day
- Monthly: ~$15

**Nightly:**
- Use Claude Sonnet for comprehensive tests
- Estimated: 200 tests/night × $0.05 = $10/night
- Monthly: ~$300

**💡 Recommendation:** Use Groq for CI/CD to keep testing costs at $0/month

### 11.2 Cost Control Measures

1. **Rate limiting:** Max 100 LLM calls per test run
2. **Caching:** Cache LLM responses for identical inputs
3. **Selective running:** Only run LLM tests on important branches
4. **Budget alerts:** Alert if costs exceed $500/month

---

## 12. Documentation

### 12.1 Integration Test README

Create `tests/integration/README.md`:
- How to set up local environment
- How to run different test suites
- How to add new integration tests
- Troubleshooting common issues

### 12.2 Developer Guide

Update main README with:
- Testing strategy overview
- Quick start for running tests
- CI/CD status badges
- Contributing guidelines for tests

---

## Summary

This plan provides a comprehensive approach to setting up integration tests for the Selective Forgetting Engine, including:

✅ Clear separation between unit, integration, and e2e tests
✅ Proper configuration management for different environments
✅ Real LLM API testing with cost controls
✅ CI/CD integration for automated testing
✅ Performance and load testing capabilities
✅ Complete documentation and developer guides

**Next Steps:** Start with Phase 1 to build the foundation, then progressively implement each phase.
