#!/bin/bash
# Setup local integration test environment
# This script prepares your local environment for running integration tests

set -e  # Exit on error

echo "🚀 Setting up integration test environment..."
echo ""

# 1. Check for Ollama installation
echo "📦 Checking for Ollama..."
if ! command -v ollama &> /dev/null; then
    echo "⚠️  Ollama not found. Installing Ollama..."
    echo "   (This requires sudo access)"
    curl -fsSL https://ollama.com/install.sh | sh
    echo "✅ Ollama installed successfully"
else
    echo "✅ Ollama is already installed"
fi

# 2. Check if Ollama service is running
echo ""
echo "🔍 Checking Ollama service..."
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo "⚠️  Ollama service not running. Please start it with:"
    echo "   ollama serve"
    echo "   (or just run 'ollama' in a separate terminal)"
    read -p "Press Enter when Ollama is running..."
fi

# 3. Pull test model
echo ""
echo "📥 Pulling llama3.1 model..."
if ollama list | grep -q "llama3.1"; then
    echo "✅ llama3.1 model already downloaded"
else
    echo "   Downloading llama3.1 (this may take several minutes)..."
    ollama pull llama3.1
    echo "✅ llama3.1 model downloaded successfully"
fi

# 4. Create local test env file if it doesn't exist
echo ""
echo "⚙️  Configuring test environment..."
if [ -f .env.test.local ]; then
    echo "✅ .env.test.local already exists"
    echo "   (If you want to reset it, delete it and run this script again)"
else
    echo "   Creating .env.test.local..."
    cat > .env.test.local << 'EOF'
# Local Integration Test Environment
# This file is for local development with Ollama (free, no API key needed)

# LLM Provider Configuration
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.0

# ChromaDB Configuration
CHROMA_PERSIST_DIR=./test_chroma_db

# Pruning Configuration
PRUNE_INTERVAL_HOURS=999
PRUNE_THRESHOLD=0.15

# Decay Scoring Parameters
DECAY_LAMBDA_T=0.01
DECAY_LAMBDA_A=0.3
DECAY_ALPHA=0.5

# Conflict Detection
CONFLICT_SIMILARITY_THRESHOLD=0.75

# Audit Configuration
AUDIT_WINDOW_DAYS=30
EOF
    echo "✅ Created .env.test.local"
fi

# 5. Check Python virtual environment
echo ""
echo "🐍 Checking Python environment..."
if [ -d "venv" ]; then
    echo "✅ Virtual environment exists"
else
    echo "⚠️  No virtual environment found"
    read -p "Would you like to create one? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        python3 -m venv venv
        echo "✅ Virtual environment created"
    fi
fi

# 6. Install dependencies
echo ""
echo "📚 Installing dependencies..."
if [ -d "venv" ]; then
    source venv/bin/activate
    pip install -q chromadb anthropic openai httpx pydantic pydantic-settings apscheduler python-dotenv pytest pytest-asyncio pytest-mock
    echo "✅ Dependencies installed in virtual environment"
else
    echo "⚠️  Skipping dependency installation (no virtual environment)"
    echo "   You can install them manually with:"
    echo "   pip install chromadb anthropic openai httpx pydantic pydantic-settings apscheduler python-dotenv pytest pytest-asyncio pytest-mock"
fi

# 7. Summary
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "✅ Integration test environment is ready!"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "📝 Quick start:"
echo ""
echo "1. Activate virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Run integration tests (excluding LLM calls):"
echo "   pytest tests/integration/ -m \"integration and not llm\" -v"
echo ""
echo "3. Run integration tests with LLM calls (uses Ollama):"
echo "   pytest tests/integration/ -m integration -v"
echo ""
echo "4. Run all tests (unit + integration):"
echo "   pytest tests/ -v"
echo ""
echo "5. Run only unit tests (fast):"
echo "   pytest tests/ -m \"not integration and not e2e\" -v"
echo ""
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "💡 Tips:"
echo "  • Make sure Ollama is running before tests: ollama serve"
echo "  • To use cloud LLM providers, set LLM_PROVIDER and LLM_API_KEY in .env.test.local"
echo "  • Integration tests create temporary ChromaDB instances in /tmp"
echo ""
