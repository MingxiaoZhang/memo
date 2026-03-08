"""
Integration tests for the Selective Forgetting Engine.

These tests verify that all components work together correctly with real dependencies:
- Real LLM APIs (Anthropic, OpenAI, Ollama)
- Real ChromaDB instances
- Real background schedulers

Tests are marked with pytest markers:
- @pytest.mark.integration - General integration tests
- @pytest.mark.llm - Tests that call real LLM APIs (costs money)
- @pytest.mark.slow - Tests that take > 10 seconds
- @pytest.mark.e2e - End-to-end workflow tests

To run integration tests:
    pytest tests/integration/ -m integration -v

To exclude LLM tests (to avoid API costs):
    pytest tests/integration/ -m "integration and not llm" -v
"""
