# Project Context for Claude Code

This is the **Selective Forgetting Engine** - a memory management system for RAG-based AI agents that implements time-based decay, conflict detection, and automatic pruning to prevent "Memory Poisoning."

## Project Overview

**Problem:** Most RAG systems treat all memories as equally valid forever, causing agents to recall outdated facts.

**Solution:** Three core mechanisms:
- **Decay Scoring** - Memories lose weight over time and by disuse
- **Conflict Detection** - LLM-powered semantic analysis detects contradictions
- **Active Pruning** - Background orchestrator garbage-collects stale memories

## Architecture

```
selective_forgetting/
├── core/               # Config, models, agent API
├── storage/            # ChromaDB backend (extensible)
├── scoring/            # Decay algorithms
├── detection/          # Conflict detection (LLM-powered)
├── llm/               # Provider abstraction (Anthropic, OpenAI, Ollama, Groq)
├── orchestration/     # Background pruner
└── cli/               # Command-line interface
```

## Key Design Principles

1. **Provider Agnostic**: Support multiple LLM providers via abstract interface
2. **Decay-First**: Every memory has a decay_score (0.0-1.0) that drives retrieval ranking
3. **Soft Deletion**: Never hard-delete user-stated facts - mark as superseded for audit
4. **Async-Native**: Use async/await throughout for scalability
5. **Test Coverage**: Unit tests mock dependencies, integration tests use real LLMs

## Data Model

```python
MemoryMetadata:
  - memory_id: UUID
  - content: str
  - decay_score: float (0.0-1.0)  # THE KEY FIELD
  - created_at: timestamp
  - last_accessed_at: timestamp
  - access_count: int
  - source: "user_stated" | "inferred" | "system"
  - confidence: float (0.0-1.0)
  - superseded_by: Optional[str]  # For conflict resolution
  - tags: list[str]
  - is_deleted: bool
```

## Common Tasks

### Adding a New LLM Provider

1. Create `selective_forgetting/llm/your_provider.py`
2. Implement `LLMClient` abstract class:
   ```python
   class YourProviderClient(LLMClient):
       def __init__(self, api_key: Optional[str], model: str, temperature: float = 0.0):
           super().__init__(model, temperature)
           # Initialize client

       async def generate(self, system: str, user: str) -> str:
           # Call API and return response
   ```
3. Add to `llm/factory.py` in `get_llm_client()`
4. Add configuration to `core/config.py`
5. Add tests to `tests/llm/test_base.py`

### Modifying Decay Algorithm

Edit `selective_forgetting/scoring/decay.py`:
- `calculate_decay_score()` - Main decay formula
- `update_decay_score()` - Apply decay to a memory
- Parameters: `DECAY_LAMBDA_T`, `DECAY_LAMBDA_A`, `DECAY_ALPHA`

Formula:
```python
time_decay = exp(-lambda_t * days_since_created)
access_decay = 1 - exp(-lambda_a * access_count)
decay_score = alpha * time_decay + (1 - alpha) * access_decay
```

### Changing Conflict Detection Logic

Edit `selective_forgetting/detection/conflict.py`:
- `check_conflict()` - LLM prompt and classification
- `find_conflicts_for_memory()` - Candidate selection
- `resolve_conflict()` - Resolution actions

Conflict types:
- `CONTRADICTION` → Mark older as superseded
- `SUPERSESSION` → Same as contradiction
- `DUPLICATE` → Keep higher confidence
- `COMPATIBLE` → Both coexist

### Adding Storage Backend

1. Implement `MemoryStore` abstract class in `storage/base.py`
2. Create new file in `storage/your_backend.py`
3. Required methods: `add_memory`, `get_memory`, `update_memory`, `query_similar`, etc.
4. Add factory pattern if needed

## Testing Strategy

### Unit Tests (Fast, Mocked)
```bash
pytest tests/ -m "not integration" -v
```
- Mock all external dependencies (LLMs, ChromaDB)
- Test pure logic and algorithms
- Should run in < 10 seconds

### Integration Tests (Real Dependencies)
```bash
pytest tests/integration/ -m integration -v
```
- Use real LLM APIs (prefer Ollama or Groq free tier)
- Use real ChromaDB instances
- Test component interactions

**Cost Control:**
- Local dev: Use Ollama (free, unlimited)
- CI/CD: Use Groq (free tier: 14,400 req/day)
- Skip expensive tests: `pytest -m "integration and not llm"`

## Configuration

All settings configurable via environment variables (`.env` file):

**Critical Settings:**
- `LLM_PROVIDER` - anthropic, openai, ollama, groq, openai-compatible
- `LLM_API_KEY` - API key (not needed for Ollama)
- `LLM_MODEL` - Model name
- `DECAY_LAMBDA_T` - Time decay rate (default: 0.01)
- `DECAY_LAMBDA_A` - Access decay rate (default: 0.3)
- `DECAY_ALPHA` - Time vs access weight (default: 0.5)
- `PRUNE_THRESHOLD` - Min score to keep (default: 0.15)
- `CONFLICT_SIMILARITY_THRESHOLD` - Similarity cutoff for LLM checks (default: 0.75)

## Code Style

- **Async by default**: All I/O operations use async/await
- **Type hints**: Use type annotations everywhere
- **Pydantic models**: For all data structures with validation
- **Logging**: Use Python logging module (not print statements)
- **Error handling**: Catch specific exceptions, use custom error classes
- **Docstrings**: All public methods need docstrings

## Important Edge Cases

1. **Empty store on first prune**: Must no-op gracefully
2. **Conflict check with 1 memory**: Skip conflict detection
3. **Malformed LLM JSON**: Retry once, then classify as COMPATIBLE
4. **access_count overflow**: Cap at 10,000
5. **Circular supersession**: Detect and raise ConflictResolutionError
6. **Similarity exactly at threshold**: Include in checks (use >= not >)

## Performance Considerations

- **Early exit optimization**: Stop checking after first DUPLICATE/SUPERSESSION found
- **Batch operations**: Update multiple memories in one transaction when possible
- **Top-k retrieval**: Fetch 3x candidates, filter, then re-rank by decay
- **LLM call limits**: Only check memories above similarity threshold (0.75)

## Documentation

- **Main docs**: `docs/` directory
- **Implementation spec**: `docs/IMPLEMENTATION_SPEC.md`
- **Integration tests**: `docs/INTEGRATION_TEST_PLAN.md`
- **LLM providers**: `docs/FREE_TIER_PROVIDERS.md`

## Common Pitfalls

❌ **Don't:** Call LLM for every memory pair (too expensive)
✅ **Do:** Filter by vector similarity first, then LLM check

❌ **Don't:** Hard-delete user_stated memories
✅ **Do:** Mark as superseded with low decay score

❌ **Don't:** Use synchronous I/O
✅ **Do:** Use async/await throughout

❌ **Don't:** Store embeddings in Python code
✅ **Do:** Let ChromaDB handle embeddings automatically

❌ **Don't:** Test with real APIs in unit tests
✅ **Do:** Mock external dependencies, use integration tests for real APIs

## Git Workflow

- **Main branch**: Production-ready code
- **Feature branches**: New features or fixes
- **Commit messages**: Use conventional commits format
  ```
  feat: Add support for new LLM provider
  fix: Resolve conflict detection edge case
  test: Add integration tests for pruner
  docs: Update README with new examples
  ```
- **Always include**: "🤖 Generated with Claude Code" in commit messages
- **Co-author**: `Co-Authored-By: Claude <noreply@anthropic.com>`

## Current Status

- ✅ Core functionality complete
- ✅ 92 unit tests passing
- ✅ 26 integration tests passing
- ✅ All LLM providers working (Anthropic, OpenAI, Ollama, Groq)
- ✅ CLI fully functional
- ✅ Documentation comprehensive

## Next Steps / TODOs

Future enhancements (out of scope for v0.1):
- [ ] Episodic vs. Semantic memory split
- [ ] Multi-user memory isolation
- [ ] Cross-session persistence for browser agents
- [ ] Embedding model fine-tuning
- [ ] Human review UI for flagged memories
- [ ] Qdrant storage backend
- [ ] Distributed pruning for large-scale deployments

## Quick Reference

**Run tests:**
```bash
pytest tests/ -v                    # All tests
pytest tests/ -m "not integration"  # Unit tests only
pytest tests/integration/ -v        # Integration tests
```

**Run CLI:**
```bash
python -m selective_forgetting remember "User likes Python"
python -m selective_forgetting list --min-score 0.3
python -m selective_forgetting prune --dry-run
python -m selective_forgetting stats
```

**Import in code:**
```python
from selective_forgetting import SelectiveForgettingAgent

agent = SelectiveForgettingAgent()
await agent.remember("User prefers dark mode")
results = await agent.recall("user preferences")
```

## Questions?

- Check `docs/` directory for detailed documentation
- Read docstrings in source code for API details
- Run tests to see examples of usage
- See `README.md` for quick start guide
