# Selective Forgetting Engine
### Memory Decay & Pruning for Long-Lived AI Agents
*Implementation Specification for Claude Code*

---

## 0. Context & Purpose

This is a complete implementation specification to be passed directly to Claude Code. Each section maps to a discrete implementation task. Follow the order as written — later modules depend on earlier ones.

**The core problem:** most RAG-based AI agent systems treat every stored memory as permanently valid and equally weighted. This causes "Memory Poisoning" — an agent confidently recalls outdated facts because stale data was never pruned. The Selective Forgetting Engine solves this with three mechanisms:

- **Decay scoring** — memories lose weight over time and by disuse
- **Conflict detection** — contradictions trigger resolution, not silent co-existence
- **Active pruning** — an async orchestrator periodically garbage-collects the knowledge base

> ⚠️ Read this entire document before writing any code. Architecture decisions in Section 1 affect every module that follows.

---

## 1. Architecture Overview

### 1.1 High-Level Component Map

Build these four layers in this order:

| Layer | Responsibility |
|---|---|
| Memory Store | ChromaDB (or Qdrant) vector store with extended metadata schema |
| Decay Engine | Computes and updates memory scores on read and on schedule |
| Conflict Detector | Identifies contradictions between memories at ingest and at prune time |
| Prune Orchestrator | Async background job that triggers garbage collection cycles |

### 1.2 Tech Stack

- **Language:** Python 3.11+
- **Vector DB:** ChromaDB (local dev) or Qdrant (production)
- **Scheduler:** APScheduler (async, in-process)
- **LLM calls:** Provider-agnostic (supports Anthropic, OpenAI, Ollama, and any OpenAI-compatible API)
- **Config:** Pydantic BaseSettings + `.env` file
- **Testing:** pytest + pytest-asyncio

### 1.3 Project Structure

```
selective_forgetting/
  __init__.py           # Public API exports
  __main__.py           # CLI entry point
  core/
    __init__.py
    config.py           # Pydantic settings
    models.py           # Memory dataclass + MemoryMetadata
    agent.py            # Main Agent interface (public API)
  storage/
    __init__.py
    base.py             # Abstract storage interface
    chromadb.py         # ChromaDB implementation
  scoring/
    __init__.py
    decay.py            # Decay algorithms
  detection/
    __init__.py
    conflict.py         # Conflict detection
  llm/
    __init__.py
    base.py             # Abstract LLM interface
    anthropic.py        # Anthropic provider
    openai.py           # OpenAI provider
    ollama.py           # Ollama provider
    factory.py          # Provider factory
  orchestration/
    __init__.py
    pruner.py           # Prune orchestrator + APScheduler
  cli/
    __init__.py
    commands.py         # CLI implementation
tests/
  __init__.py
  conftest.py           # Shared fixtures
  core/
    test_agent.py
    test_models.py
  scoring/
    test_decay.py
  detection/
    test_conflict.py
  storage/
    test_chromadb.py
  orchestration/
    test_pruner.py
```

---

## 2. Data Model

### 2.1 Memory Metadata Schema

Every memory stored in the vector DB must carry this metadata. Define this as a Pydantic model in `models.py`:

```python
class MemoryMetadata(BaseModel):
    memory_id: str              # UUID
    content: str                # Raw text of the memory
    created_at: float           # Unix timestamp
    last_accessed_at: float     # Updated on every retrieval
    access_count: int           # Incremented on every retrieval
    decay_score: float          # 0.0 (dead) to 1.0 (fully alive)
    source: str                 # 'user_stated' | 'inferred' | 'system'
    confidence: float           # Initial confidence 0.0–1.0
    superseded_by: str | None   # ID of newer contradicting memory
    tags: list[str]             # e.g. ['location', 'preference']
```

> ⚠️ `superseded_by` is the key field for conflict resolution. When a conflict is resolved, the older memory is not deleted immediately — it is marked superseded and its `decay_score` is forced to `0.1` so it is retrievable for audit but ranked last.

### 2.2 Memory Taxonomy (`source` field)

| Source Value | Meaning |
|---|---|
| `user_stated` | User explicitly said this fact (initial confidence: 0.95) |
| `inferred` | Agent inferred this from context (initial confidence: 0.6) |
| `system` | Set by the application programmatically (initial confidence: 1.0) |

---

## 3. Decay Engine (`decay.py`)

### 3.1 The Decay Formula

Implement a combined decay function with two components that multiply together.

**Time decay** (how old is the memory?):
```
time_decay = exp(-lambda_t * days_since_created)
```

**Access decay** (how often is it retrieved?):
```
access_decay = 1 - exp(-lambda_a * access_count)
```

**Combined score:**
```
decay_score = alpha * time_decay + (1 - alpha) * access_decay
```

| Parameter | Default | Meaning |
|---|---|---|
| `lambda_t` | `0.01` | Time decay rate (half-life ~69 days) |
| `lambda_a` | `0.3` | Access decay rate (diminishing returns after ~10 accesses) |
| `alpha` | `0.5` | Weight between time and access components |

All three parameters must be configurable via `config.py` as environment variables: `DECAY_LAMBDA_T`, `DECAY_LAMBDA_A`, `DECAY_ALPHA`.

### 3.2 Score Update Triggers

Recalculate `decay_score` in two situations:

- **On read:** every time a memory is retrieved, update `last_accessed_at`, increment `access_count`, and recalculate `decay_score` in place.
- **On prune cycle:** the orchestrator recalculates scores for all memories and marks any below `PRUNE_THRESHOLD` as candidates for deletion.

### 3.3 Prune Threshold

Default `PRUNE_THRESHOLD = 0.15`. Memories below this after a prune cycle are handled as follows:

- **Soft-deleted** if `superseded_by` is set (mark `is_deleted=True`, retain for 30-day audit window)
- **Flagged for human review** if `source == 'user_stated'` (never auto-delete user-stated facts)
- **Hard-deleted** otherwise

---

## 4. Conflict Detection (`conflict.py`)

### 4.1 When Conflict Detection Runs

- **At ingest time:** before storing a new memory, check it against the top-10 most similar existing memories
- **At prune time:** the orchestrator runs a full conflict scan across all memories with `decay_score > 0.3`

### 4.2 Similarity-First Candidate Selection

Before calling the LLM, use vector similarity to narrow candidates. Only run LLM conflict checks on memory pairs with cosine similarity > `0.75`. This keeps LLM costs bounded.

### 4.3 LLM Conflict Check

For each candidate pair above the similarity threshold, call Claude with this prompt structure:

```
system: You are a memory conflict detector. Given two memory statements,
        classify their relationship as one of:
        CONTRADICTION | SUPERSESSION | DUPLICATE | COMPATIBLE

user: Memory A (created {date_a}): {content_a}
      Memory B (created {date_b}): {content_b}
      Respond in JSON: {"relationship", "confidence", "explanation", "keep"}
```

> ⚠️ The `keep` field should be `"A"`, `"B"`, or `"both"`. Implement structured output parsing using Pydantic to validate the JSON response before acting on it.

### 4.4 Resolution Actions by Classification

| Classification | Action |
|---|---|
| `CONTRADICTION` | Mark older memory `superseded_by=newer.id`, set older `decay_score=0.1` |
| `SUPERSESSION` | Same as CONTRADICTION — newer fact replaces older fact |
| `DUPLICATE` | Keep the one with higher confidence, soft-delete the other |
| `COMPATIBLE` | No action — both memories coexist |

---

## 5. Prune Orchestrator (`pruner.py`)

### 5.1 Scheduling

Use APScheduler's `AsyncIOScheduler`. Default schedule: every 6 hours. Configurable via `PRUNE_INTERVAL_HOURS`.

```python
scheduler = AsyncIOScheduler()
scheduler.add_job(run_prune_cycle, 'interval',
                  hours=settings.prune_interval_hours)
```

### 5.2 Prune Cycle Steps

Execute these steps in order within each cycle:

1. **Recalculate decay scores** — fetch all non-deleted memories, recompute `decay_score` for each, batch-update the store.
2. **Conflict scan** — run the LLM conflict check on all memory pairs with `decay_score > 0.3` and similarity > `0.75`. Apply resolution actions.
3. **Prune low-score memories** — apply the threshold rules from Section 3.3.
4. **Emit a prune report** — log a structured JSON summary of what was updated, flagged, and deleted.

### 5.3 Prune Report Schema

```python
class PruneReport(BaseModel):
    cycle_id: str
    started_at: float
    duration_seconds: float
    memories_scanned: int
    scores_updated: int
    conflicts_found: int
    memories_pruned: int
    memories_flagged_for_review: int
```

> ⚠️ Persist each `PruneReport` to a `prune_logs/` directory as a JSON file named by `cycle_id`. This audit trail is critical for debugging memory loss issues.

---

## 6. Agent Wrapper (`agent.py`)

### 6.1 Purpose

The agent wrapper intercepts all memory reads and writes to apply decay scoring transparently. Application code should only interact with the agent wrapper, never the store directly.

### 6.2 `remember()` — Writing a Memory

```python
async def remember(content: str, source: str,
                   tags: list[str] = [],
                   confidence: float = 0.8) -> str:
    # 1. Run conflict check against existing memories
    # 2. If no contradiction: embed and store with full metadata
    # 3. If contradiction found: apply resolution, then store
    # 4. Return memory_id
```

### 6.3 `recall()` — Reading Memories

```python
async def recall(query: str, top_k: int = 5,
                 min_decay_score: float = 0.2) -> list[Memory]:
    # 1. Embed query, retrieve top_k * 3 candidates
    # 2. Filter out memories below min_decay_score
    # 3. Re-rank by: similarity * decay_score
    # 4. Update last_accessed_at and access_count for returned memories
    # 5. Return top_k after re-ranking
```

> ⚠️ The combined ranking score (`similarity * decay_score`) is the key innovation for retrieval. A highly similar but stale memory should rank below a slightly less similar but fresh one.

---

## 7. Configuration (`config.py`)

All settings must be configurable via environment variables with sensible defaults. Use Pydantic `BaseSettings`.

| Env Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | LLM provider: `anthropic`, `openai`, `ollama`, or `openai-compatible` |
| `LLM_API_KEY` | *(optional)* | API key (not required for local models like Ollama) |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Model name (e.g., `gpt-4`, `llama3.1`, etc.) |
| `LLM_BASE_URL` | *(provider default)* | Custom API base URL for OpenAI-compatible APIs |
| `LLM_TEMPERATURE` | `0.0` | Temperature for conflict detection calls |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Local ChromaDB storage path |
| `DECAY_LAMBDA_T` | `0.01` | Time decay rate |
| `DECAY_LAMBDA_A` | `0.3` | Access decay rate |
| `DECAY_ALPHA` | `0.5` | Time vs. access weighting |
| `PRUNE_THRESHOLD` | `0.15` | Minimum decay_score to retain a memory |
| `PRUNE_INTERVAL_HOURS` | `6` | How often the orchestrator runs |
| `CONFLICT_SIMILARITY_THRESHOLD` | `0.75` | Cosine similarity cutoff for LLM conflict checks |
| `AUDIT_WINDOW_DAYS` | `30` | How long soft-deleted memories are retained |

---

## 8. Tests

### 8.1 Required Test Cases

Implement all of the following. Do not skip any.

**`test_decay.py`**
- `test_new_memory_has_high_score` — a memory created now with 0 accesses should have `decay_score > 0.45`
- `test_old_memory_decays` — a memory created 180 days ago with 0 accesses should have `decay_score < 0.2`
- `test_frequent_access_resists_decay` — a memory created 90 days ago with 20 accesses should have `decay_score > 0.5`
- `test_decay_parameters_are_configurable` — overriding `lambda_t=0.1` should produce lower scores than default

**`test_conflict.py`**
- `test_contradiction_detected` — `"I live in London"` vs `"I moved to Berlin last month"` should return `CONTRADICTION`
- `test_compatible_memories_pass` — `"I like coffee"` vs `"I prefer tea in the morning"` should return `COMPATIBLE`
- `test_duplicate_detected` — two nearly identical statements should return `DUPLICATE`
- `test_older_memory_superseded` — on `CONTRADICTION`, older memory's `superseded_by` should be set to the newer memory's ID

**`test_pruner.py`**
- `test_prune_cycle_removes_low_score` — inject a memory with forced `decay_score=0.05`, run prune cycle, confirm it is soft-deleted
- `test_user_stated_not_auto_deleted` — a `user_stated` memory with a low score should be flagged, not deleted
- `test_prune_report_is_written` — after a cycle, a JSON report file should exist in `prune_logs/`

### 8.2 Test Fixtures (`conftest.py`)

- An in-memory ChromaDB instance (no disk persistence between tests)
- A mock LLM client that returns preset conflict classifications (avoid real API calls in unit tests)
- Helper functions: `make_memory(content, days_old, access_count)` and `inject_memory(store, memory)`

---

## 9. CLI (`cli.py`)

Implement using Python's `argparse` with these commands:

| Command | Behavior |
|---|---|
| `python -m selective_forgetting inspect <memory_id>` | Print full metadata for one memory including current `decay_score` |
| `python -m selective_forgetting list --min-score 0.3` | List all memories above a decay threshold |
| `python -m selective_forgetting prune --dry-run` | Simulate a prune cycle and print what would be deleted, without making changes |
| `python -m selective_forgetting prune` | Run a real prune cycle immediately, outside of the scheduler |
| `python -m selective_forgetting remember '<text>'` | Manually inject a memory from the command line |

---

## 9.5. LLM Provider Abstraction (`llm.py`)

### 9.5.1 Purpose

Create a unified interface for calling different LLM providers. This allows the conflict detection module to work with any LLM backend without code changes.

### 9.5.2 LLM Client Interface

Implement an abstract base class and concrete implementations for each provider:

```python
class LLMClient(ABC):
    @abstractmethod
    async def generate(self, system: str, user: str) -> str:
        """Generate a response from the LLM."""
        pass
```

### 9.5.3 Supported Providers

Implement these concrete classes:

| Class | Provider | Notes |
|---|---|---|
| `AnthropicClient` | Anthropic | Uses `anthropic` Python SDK |
| `OpenAIClient` | OpenAI | Uses `openai` Python SDK |
| `OllamaClient` | Ollama | Uses `httpx` to call local Ollama API |
| `OpenAICompatibleClient` | Any OpenAI-compatible API | Generic wrapper with custom base URL |

### 9.5.4 Factory Function

Provide a factory function that returns the appropriate client based on config:

```python
def get_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "anthropic":
        return AnthropicClient(api_key=settings.llm_api_key, model=settings.llm_model)
    elif settings.llm_provider == "openai":
        return OpenAIClient(api_key=settings.llm_api_key, model=settings.llm_model)
    # ... etc
```

### 9.5.5 Error Handling

All implementations must handle:
- Missing API keys (raise `LLMConfigError`)
- Network timeouts (retry once, then raise `LLMCallError`)
- Rate limiting (exponential backoff, max 3 retries)
- Malformed responses (return empty string, log warning)

---

## 10. Implementation Order

Follow this order exactly to avoid circular dependencies. Do not proceed to the next module until the current module's tests pass.

1. `core/config.py` — settings first, everything depends on this
2. `core/models.py` — data classes, no dependencies
3. `llm/` — LLM provider abstraction (`base.py`, then provider files, then `factory.py`)
4. `storage/` — Storage abstraction (`base.py`, then `chromadb.py`)
5. `scoring/decay.py` — pure functions, depends on `core/models.py` only
6. `detection/conflict.py` — depends on `storage/base.py` and `llm/`
7. `core/agent.py` — depends on `storage/`, `scoring/`, `detection/`
8. `orchestration/pruner.py` — depends on all of the above
9. `cli/commands.py` — depends on `core/agent.py` and `orchestration/pruner.py`
10. `tests/` — implement alongside each module, mirroring the directory structure

---

## 11. Known Edge Cases to Handle

| Edge Case | Required Handling |
|---|---|
| Empty memory store on first prune cycle | Prune cycle must no-op gracefully, not raise an exception |
| Conflict check on a store with only 1 memory | No candidates to compare — skip conflict check, store directly |
| Two memories with similarity exactly at threshold | Include in conflict check (use `>=` not `>`) |
| LLM returns malformed JSON for conflict check | Retry once, then classify as `COMPATIBLE` and log a warning |
| `access_count` overflow on very long-lived agents | Cap `access_count` at `10000` in the update logic |
| Circular supersession (A supersedes B, B supersedes A) | Detect and raise `ConflictResolutionError`, log and skip |

---

## 12. Out of Scope (Future Extensions)

The following are explicitly out of scope for this implementation:

- Episodic vs. Semantic memory split (separate stores for events vs. facts)
- Multi-user memory isolation (all memories currently share one namespace)
- Cross-session memory persistence for browser-based agents
- Embedding model fine-tuning for domain-specific memory retrieval
- A human review UI for memories flagged for review
