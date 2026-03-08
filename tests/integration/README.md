# Integration Tests

This directory contains integration tests for the Selective Forgetting Engine. Unlike unit tests that mock external dependencies, integration tests verify that all components work together correctly with real dependencies.

## Overview

Integration tests use:
- **Real LLM APIs** (Anthropic, OpenAI, Ollama)
- **Real ChromaDB** instances
- **Real background schedulers**
- **Actual conflict detection** and pruning logic

## Quick Start

### 1. Setup Local Environment

Run the setup script to install Ollama and configure your environment:

```bash
bash scripts/setup_integration_tests.sh
```

This will:
- Install Ollama (if not present)
- Download the llama3.1 model
- Create `.env.test.local` configuration
- Install Python dependencies

### 2. Run Integration Tests

Activate your virtual environment:

```bash
source venv/bin/activate
```

Run all integration tests (excluding LLM calls to avoid API costs):

```bash
pytest tests/integration/ -m "integration and not llm" -v
```

Run integration tests with LLM calls (uses Ollama locally):

```bash
pytest tests/integration/ -m integration -v
```

## Test Markers

Tests are organized using pytest markers:

| Marker | Description | Example |
|--------|-------------|---------|
| `@pytest.mark.integration` | General integration test | Tests with real ChromaDB |
| `@pytest.mark.llm` | Calls real LLM APIs | May cost money |
| `@pytest.mark.slow` | Takes > 10 seconds | Large dataset tests |
| `@pytest.mark.e2e` | End-to-end workflow | Complete user scenarios |

### Running Specific Test Types

```bash
# Only integration tests (no LLM calls)
pytest tests/integration/ -m "integration and not llm" -v

# Only LLM tests (costs money with cloud providers)
pytest tests/integration/ -m llm -v

# Only slow tests
pytest tests/integration/ -m slow -v

# End-to-end tests
pytest tests/integration/ -m e2e -v
```

## Test Structure

```
tests/integration/
├── README.md                      # This file
├── __init__.py                    # Package marker
├── conftest.py                    # Integration test fixtures
├── test_llm_providers.py         # Real LLM API tests
├── test_agent_workflows.py       # End-to-end agent tests
├── test_pruner_cycles.py         # Pruner orchestrator tests
└── test_memory_lifecycle.py      # Complete memory lifecycle tests
```

## Configuration

### Local Development (`.env.test.local`)

**Default:** Uses Ollama for free local testing:

```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434
# No API key needed!
```

**Alternative:** Use Groq for cloud-based free tier:

```bash
LLM_PROVIDER=groq
LLM_API_KEY=gsk_...  # Free at https://console.groq.com
LLM_MODEL=llama-3.3-70b-versatile
```

**Note:** `.env.test.local` is gitignored. You must create it locally.

### CI/CD (`.env.test.ci`)

**Default:** Uses Groq (FREE tier with 14,400 requests/day):

```bash
LLM_PROVIDER=groq
LLM_API_KEY=${GROQ_API_KEY}  # From GitHub secrets
LLM_MODEL=llama-3.3-70b-versatile
```

**Alternative:** Use paid cloud providers:

```bash
# Anthropic (paid)
LLM_PROVIDER=anthropic
LLM_API_KEY=${ANTHROPIC_API_KEY}
LLM_MODEL=claude-3-haiku-20240307

# OpenAI (paid)
LLM_PROVIDER=openai
LLM_API_KEY=${OPENAI_API_KEY}
LLM_MODEL=gpt-3.5-turbo
```

**Note:** `.env.test.ci` is committed to the repository.

**💡 See [docs/FREE_TIER_PROVIDERS.md](../../docs/FREE_TIER_PROVIDERS.md) for detailed comparison of free tier options.**

### Nightly Tests (`.env.test.nightly`)

Uses full models for comprehensive testing:

```bash
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-20250514
```

## Fixtures

### `integration_settings`
Session-scoped settings loaded from environment files.

```python
def test_something(integration_settings):
    assert integration_settings.llm_provider == "ollama"
```

### `integration_agent`
Function-scoped agent with real LLM and isolated ChromaDB.

```python
async def test_workflow(integration_agent):
    await integration_agent.remember("User likes Python")
    results = await integration_agent.recall("programming languages")
    assert len(results) > 0
```

### `real_llm_client`
Real LLM client for testing providers directly.

```python
async def test_llm_provider(real_llm_client):
    response = await real_llm_client.generate(
        system="You are a helpful assistant",
        user="What is 2+2?"
    )
    assert "4" in response
```

### `integration_orchestrator`
Real pruner orchestrator for testing cycles.

```python
async def test_prune_cycle(integration_orchestrator):
    report = await integration_orchestrator.run_prune_cycle()
    assert report.memories_scanned >= 0
```

### `sample_memories`
Pre-loaded sample memory data from `tests/fixtures/sample_memories.json`.

```python
def test_with_samples(sample_memories, integration_agent):
    contradictions = sample_memories["contradictions"]
    # Use sample data in tests
```

## Writing Integration Tests

### Example: Basic Integration Test

```python
import pytest

@pytest.mark.integration
async def test_remember_and_recall(integration_agent):
    """Test complete remember -> recall workflow with real LLM"""
    # Remember some facts
    await integration_agent.remember(
        "User prefers dark mode",
        source="user_stated"
    )

    # Recall related memories
    results = await integration_agent.recall(
        "What are the user's preferences?",
        top_k=5
    )

    # Verify results
    assert len(results) > 0
    assert any("dark mode" in r.content.lower() for r in results)
```

### Example: LLM Test (Costs Money)

```python
import pytest
from tests.integration.conftest import skip_if_no_api_key

@pytest.mark.integration
@pytest.mark.llm
@skip_if_no_api_key
async def test_conflict_detection_real_llm(integration_agent):
    """Test conflict detection with real LLM API"""
    # Add contradicting memories
    await integration_agent.remember("I live in London")
    await integration_agent.remember("I moved to Berlin last week")

    # Run conflict detection
    # This will call the real LLM API
    conflicts = await integration_agent.detect_conflicts()

    # Verify conflict was detected
    assert len(conflicts) > 0
```

### Example: End-to-End Test

```python
import pytest

@pytest.mark.e2e
@pytest.mark.slow
async def test_complete_memory_lifecycle(integration_agent):
    """Test complete memory lifecycle from creation to pruning"""
    # Phase 1: Add memories
    for i in range(100):
        await integration_agent.remember(f"Fact {i}")

    # Phase 2: Access some memories frequently
    for _ in range(10):
        await integration_agent.recall("Fact 0")

    # Phase 3: Run prune cycle
    from selective_forgetting.orchestration.pruner import run_prune_once
    report = await run_prune_once(integration_agent.settings)

    # Phase 4: Verify behavior
    assert report.memories_scanned == 100
    assert report.scores_updated > 0
```

## Best Practices

1. **Use `tmp_path` for isolation**: Each test gets its own ChromaDB instance
2. **Clean up after tests**: Fixtures handle cleanup automatically
3. **Mark LLM tests appropriately**: Use `@pytest.mark.llm` for tests that cost money
4. **Use local Ollama for development**: Only use cloud APIs in CI/CD
5. **Test real scenarios**: Integration tests should reflect actual usage patterns

## Troubleshooting

### Ollama Connection Errors

**Problem**: `ConnectionError: Cannot connect to Ollama at http://localhost:11434`

**Solution**: Make sure Ollama is running:
```bash
ollama serve
# Or just run: ollama
```

### API Key Errors

**Problem**: `Tests skipped: No LLM API key set`

**Solution**:
- For local testing: Use Ollama (no API key needed)
- For cloud testing: Set `LLM_API_KEY` in `.env.test.local`

```bash
# .env.test.local
LLM_PROVIDER=anthropic
LLM_API_KEY=sk-ant-...
```

### ChromaDB Persistence Issues

**Problem**: ChromaDB data from previous tests affecting new tests

**Solution**: Each test gets a fresh `tmp_path` directory. If issues persist:
```bash
# Clean up any test databases
rm -rf ./test_chroma_db
rm -rf /tmp/test_chroma_db
```

### Slow Tests

**Problem**: Integration tests taking too long

**Solution**:
- Run only fast tests: `pytest tests/integration/ -m "integration and not slow"`
- Use Ollama instead of cloud APIs (faster)
- Reduce dataset sizes in tests

## Cost Management

### Estimated Costs

| Environment | Provider | Model | Est. Cost/Month |
|-------------|----------|-------|----------------|
| Local Dev | Ollama | llama3.1 | **$0 (Free)** |
| CI/CD | **Groq** | llama-3.3-70b | **$0 (Free tier)** |
| Nightly | Anthropic | claude-sonnet-4 | ~$300 (paid) |

**Recommended FREE setup for testing:**
- **Local:** Ollama (unlimited, local inference)
- **CI/CD:** Groq (14,400 req/day free tier)
- **Total cost:** $0/month for development and testing!

### Cost Controls

1. **Use markers to skip LLM tests**:
   ```bash
   pytest tests/integration/ -m "integration and not llm"
   ```

2. **Use Ollama for development**:
   - Free local inference
   - No API keys needed
   - Fast iteration

3. **Limit LLM tests in CI**:
   - Only run on main branch
   - Only run on PR merge
   - Use cheaper models (Haiku instead of Sonnet)

4. **Set up budget alerts**:
   - Monitor Anthropic/OpenAI usage
   - Alert if costs exceed $500/month

## Next Steps

After completing Phase 1 (Foundation), the next phases are:

### Phase 2: Core Integration Tests
- [ ] Implement `test_llm_providers.py`
- [ ] Implement `test_agent_workflows.py`
- [ ] Add more sample test data

### Phase 3: Advanced Tests
- [ ] Implement `test_pruner_cycles.py`
- [ ] Implement `test_memory_lifecycle.py`
- [ ] Add performance tests

### Phase 4: CI/CD
- [ ] Set up GitHub Actions workflows
- [ ] Configure secret management
- [ ] Set up nightly test runs

For more details, see [INTEGRATION_TEST_PLAN.md](../../INTEGRATION_TEST_PLAN.md).
