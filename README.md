# Selective Forgetting Engine

**Memory Decay & Pruning for Long-Lived AI Agents**

A production-ready memory management system that prevents "Memory Poisoning" in RAG-based AI agents by implementing time-based decay, conflict detection, and automatic pruning.

## The Problem

Most RAG-based AI agent systems treat every stored memory as permanently valid and equally weighted. This causes **Memory Poisoning** — an agent confidently recalls outdated facts because stale data was never pruned.

## The Solution

The Selective Forgetting Engine implements three core mechanisms:

- **Decay Scoring** — Memories lose weight over time and by disuse
- **Conflict Detection** — Contradictions trigger resolution, not silent co-existence
- **Active Pruning** — An async orchestrator periodically garbage-collects the knowledge base

## Features

✅ **Provider-Agnostic LLM Support** — Works with Anthropic, OpenAI, Ollama, Groq (free tier!), and any OpenAI-compatible API
✅ **Time & Access-Based Decay** — Configurable exponential decay algorithms
✅ **LLM-Powered Conflict Detection** — Semantic analysis of memory contradictions
✅ **Automated Pruning** — Background orchestrator with configurable schedules
✅ **Audit Trail** — Soft-deletion with retention windows for compliance
✅ **Extensible Architecture** — Plugin-style storage and LLM backends
✅ **Full Test Coverage** — Comprehensive test suite included

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd selective-forgetting

# Install dependencies
pip install -e .

# For development (includes test dependencies)
pip install -e ".[dev]"
```

### Configuration

Create a `.env` file (or set environment variables):

```bash
# LLM Provider Configuration
LLM_PROVIDER=anthropic              # anthropic, openai, ollama, groq, or openai-compatible
LLM_API_KEY=your_api_key_here      # Not required for Ollama
LLM_MODEL=claude-sonnet-4-20250514
LLM_TEMPERATURE=0.0

# FREE OPTIONS for development/testing:
# 1. Ollama (local, unlimited):
#    LLM_PROVIDER=ollama
#    LLM_MODEL=llama3.1
#    LLM_BASE_URL=http://localhost:11434
#
# 2. Groq (cloud, 14,400 req/day free):
#    LLM_PROVIDER=groq
#    LLM_API_KEY=your_groq_key  # Get free at console.groq.com
#    LLM_MODEL=llama-3.3-70b-versatile

# ChromaDB Configuration
CHROMA_PERSIST_DIR=./chroma_db

# Decay Engine Parameters
DECAY_LAMBDA_T=0.01                 # Time decay rate (half-life ~69 days)
DECAY_LAMBDA_A=0.3                  # Access decay rate
DECAY_ALPHA=0.5                     # Weight between time and access

# Pruning Configuration
PRUNE_THRESHOLD=0.15                # Minimum decay score to retain
PRUNE_INTERVAL_HOURS=6              # How often pruning runs

# Conflict Detection
CONFLICT_SIMILARITY_THRESHOLD=0.75  # Cosine similarity cutoff for LLM checks

# Audit Configuration
AUDIT_WINDOW_DAYS=30                # Soft-delete retention period
```

### Basic Usage

```python
import asyncio
from selective_forgetting import SelectiveForgettingAgent

async def main():
    # Initialize the agent
    agent = SelectiveForgettingAgent()

    # Store memories
    memory_id = await agent.remember(
        "User prefers dark mode",
        source="user_stated",
        tags=["preference", "ui"],
        confidence=0.95,
    )

    # Recall memories
    memories = await agent.recall(
        query="user interface preferences",
        top_k=5,
        min_decay_score=0.2,
    )

    for memory in memories:
        print(f"{memory.metadata.content} (score: {memory.metadata.decay_score:.2f})")

if __name__ == "__main__":
    asyncio.run(main())
```

### CLI Usage

```bash
# Remember a fact
python -m selective_forgetting remember "User lives in San Francisco" --source user_stated

# List all memories above a decay threshold
python -m selective_forgetting list --min-score 0.3

# Inspect a specific memory
python -m selective_forgetting inspect <memory-id>

# Run a prune cycle manually
python -m selective_forgetting prune

# Dry-run (simulate without changes)
python -m selective_forgetting prune --dry-run

# Show statistics
python -m selective_forgetting stats
```

## Architecture

### Project Structure

```
selective_forgetting/
├── core/               # Core functionality (config, models, agent)
├── storage/            # Storage backends (ChromaDB, extensible)
├── scoring/            # Decay algorithms and ranking
├── detection/          # Conflict detection and resolution
├── llm/                # LLM provider abstraction
├── orchestration/      # Background pruning orchestrator
└── cli/                # Command-line interface
```

### How It Works

#### 1. **Decay Scoring**

Each memory has a `decay_score` (0.0 to 1.0) calculated from two components:

```
time_decay = exp(-λ_t × days_since_created)
access_decay = 1 - exp(-λ_a × access_count)
decay_score = α × time_decay + (1 - α) × access_decay
```

Fresh, frequently-accessed memories score higher and are prioritized in retrieval.

#### 2. **Conflict Detection**

When storing a new memory:
1. Find top-10 most similar existing memories (vector similarity)
2. For pairs above similarity threshold (0.75), call LLM to classify relationship:
   - `CONTRADICTION` → Mark older memory as superseded
   - `SUPERSESSION` → Same as contradiction
   - `DUPLICATE` → Keep higher confidence, delete other
   - `COMPATIBLE` → Both coexist

#### 3. **Automated Pruning**

Background orchestrator runs every 6 hours (configurable):
1. Recalculate decay scores for all memories
2. Scan for conflicts between high-score memories
3. Prune memories below threshold:
   - **Soft-delete** if superseded (retained for audit)
   - **Flag for review** if user-stated (never auto-delete)
   - **Hard-delete** otherwise

#### 4. **Retrieval Re-Ranking**

Query results are re-ranked by **combined score**:

```
rank = similarity × decay_score
```

This ensures stale memories don't outrank fresh ones just because they're semantically similar.

## LLM Provider Configuration

### Anthropic (Claude)

```bash
LLM_PROVIDER=anthropic
LLM_API_KEY=sk-ant-...
LLM_MODEL=claude-sonnet-4-20250514
```

### OpenAI (GPT)

```bash
LLM_PROVIDER=openai
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4
```

### Ollama (Local, Free)

**Best for:** Local development, unlimited requests

```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434  # Optional, this is the default
# No API key required
```

Setup:
```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3.1

# Run Ollama
ollama serve
```

### Groq (Cloud, Free Tier)

**Best for:** CI/CD testing, fast inference

```bash
LLM_PROVIDER=groq
LLM_API_KEY=gsk_...  # Get free at https://console.groq.com
LLM_MODEL=llama-3.3-70b-versatile
```

**Free tier:** 14,400 requests/day, extremely fast inference

**Recommended models:**
- `llama-3.3-70b-versatile` - Best quality
- `llama-3.1-8b-instant` - Fastest
- `mixtral-8x7b-32768` - Long context

### OpenAI-Compatible APIs

```bash
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_key  # Optional
LLM_MODEL=your-model
LLM_BASE_URL=https://your-api-endpoint.com/v1
```

## Testing

### Unit Tests (Fast, Mocked)

```bash
# Run all unit tests
pytest tests/ -m "not integration and not e2e" -v

# Run with coverage
pytest tests/ --cov=selective_forgetting --cov-report=html

# Run specific test file
pytest tests/scoring/test_decay.py

# Run specific test
pytest tests/scoring/test_decay.py::test_new_memory_has_high_score
```

### Integration Tests (Real Dependencies)

Integration tests use real LLM APIs and ChromaDB. **Use free tier providers to avoid costs!**

```bash
# Setup integration tests (installs Ollama, configures environment)
bash scripts/setup_integration_tests.sh

# Run integration tests with Ollama (local, free)
pytest tests/integration/ -m integration -v

# Run integration tests with Groq (cloud, free tier)
LLM_PROVIDER=groq LLM_API_KEY=gsk_... pytest tests/integration/ -m integration -v
```

See [tests/integration/README.md](tests/integration/README.md) for detailed integration test documentation.

**Free tier options:** See [docs/FREE_TIER_PROVIDERS.md](docs/FREE_TIER_PROVIDERS.md) for cost comparison and setup guides.

### Test Structure

Tests mirror the source code structure:

```
tests/
├── conftest.py              # Shared fixtures
├── core/
│   ├── test_agent.py
│   └── test_models.py
├── scoring/
│   └── test_decay.py        # Decay scoring tests
├── detection/
│   └── test_conflict.py     # Conflict detection tests
└── orchestration/
    └── test_pruner.py       # Pruning orchestrator tests
```

## Advanced Usage

### Custom Storage Backend

Implement the `MemoryStore` interface:

```python
from selective_forgetting.storage.base import MemoryStore

class MyCustomStore(MemoryStore):
    def add_memory(self, memory: Memory) -> None:
        # Your implementation
        pass

    # Implement other abstract methods...
```

### Custom LLM Provider

Implement the `LLMClient` interface:

```python
from selective_forgetting.llm.base import LLMClient

class MyCustomLLM(LLMClient):
    async def generate(self, system: str, user: str) -> str:
        # Your implementation
        pass
```

### Manual Pruning with Custom Logic

```python
from selective_forgetting.orchestration import PruneOrchestrator

orchestrator = PruneOrchestrator(settings=my_settings)

# Run a one-time prune cycle
report = await orchestrator.run_prune_cycle(dry_run=False)

print(f"Pruned {report.memories_pruned} memories")
print(f"Flagged {report.memories_flagged_for_review} for review")
```

## Configuration Reference

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `LLM_PROVIDER` | `anthropic` | LLM provider (`anthropic`, `openai`, `ollama`, `openai-compatible`) |
| `LLM_API_KEY` | — | API key (not required for Ollama) |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Model name |
| `LLM_BASE_URL` | *(varies)* | Custom API endpoint |
| `LLM_TEMPERATURE` | `0.0` | Temperature for conflict detection |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `DECAY_LAMBDA_T` | `0.01` | Time decay rate (half-life ~69 days) |
| `DECAY_LAMBDA_A` | `0.3` | Access decay rate |
| `DECAY_ALPHA` | `0.5` | Time vs. access weighting |
| `PRUNE_THRESHOLD` | `0.15` | Minimum decay score to retain |
| `PRUNE_INTERVAL_HOURS` | `6` | Pruning frequency |
| `CONFLICT_SIMILARITY_THRESHOLD` | `0.75` | Similarity cutoff for LLM checks |
| `AUDIT_WINDOW_DAYS` | `30` | Soft-delete retention period |

## Roadmap

Future enhancements (out of scope for v0.1):

- [ ] Episodic vs. Semantic memory split
- [ ] Multi-user memory isolation
- [ ] Cross-session persistence for browser agents
- [ ] Embedding model fine-tuning
- [ ] Human review UI for flagged memories
- [ ] Qdrant storage backend
- [ ] Distributed pruning for large-scale deployments

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Citation

```bibtex
@software{selective_forgetting_2025,
  title={Selective Forgetting Engine: Memory Decay & Pruning for Long-Lived AI Agents},
  year={2025},
}
```
