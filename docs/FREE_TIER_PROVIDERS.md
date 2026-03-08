# Free Tier LLM Providers

This document explains how to use free-tier LLM providers with the Selective Forgetting Engine, particularly useful for development and CI/CD integration tests.

## Overview

The Selective Forgetting Engine supports multiple LLM providers, including several with generous free tiers:

| Provider | Type | Free Tier | Best For |
|----------|------|-----------|----------|
| **Ollama** | Local | ∞ Unlimited | Local development |
| **Groq** | Cloud | 14,400 req/day | CI/CD testing |
| Anthropic | Cloud | None | Production |
| OpenAI | Cloud | Limited credits | Production |

## Ollama (Local, Completely Free)

### Overview
- **Type:** Local inference
- **Cost:** $0 (runs on your hardware)
- **Limits:** None (only limited by your hardware)
- **Latency:** Low (local)
- **Models:** llama3.1, llama3.2, mixtral, gemma, etc.

### Setup

1. **Install Ollama:**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

2. **Pull a model:**
   ```bash
   ollama pull llama3.1
   ```

3. **Configure `.env`:**
   ```bash
   LLM_PROVIDER=ollama
   LLM_MODEL=llama3.1
   LLM_BASE_URL=http://localhost:11434
   LLM_TEMPERATURE=0.0
   # No API key needed!
   ```

4. **Run Ollama:**
   ```bash
   ollama serve
   # Or just: ollama
   ```

### Recommended Models

- **llama3.1** (8B) - Fast, good quality, 4.7GB
- **llama3.3** (70B) - Best quality, slower, 40GB
- **mixtral** (8x7B) - Good balance, 26GB
- **gemma** (7B) - Fast, smaller, 5.2GB

### Pros & Cons

✅ **Pros:**
- Completely free
- No rate limits
- Low latency
- Privacy (data stays local)
- No internet required

❌ **Cons:**
- Requires local resources (RAM, GPU optional)
- Initial model download time
- Quality varies by model

## Groq (Cloud, Free Tier)

### Overview
- **Type:** Cloud inference
- **Cost:** $0 for free tier
- **Limits:** 14,400 requests/day, 10 requests/minute
- **Latency:** Very low (fastest in industry)
- **Models:** llama-3.3-70b, llama-3.1-8b, mixtral-8x7b, gemma-7b

### Setup

1. **Get API key:**
   - Visit https://console.groq.com
   - Sign up (free)
   - Create API key

2. **Configure `.env`:**
   ```bash
   LLM_PROVIDER=groq
   LLM_API_KEY=gsk_...  # Your Groq API key
   LLM_MODEL=llama-3.3-70b-versatile
   LLM_TEMPERATURE=0.0
   ```

### Rate Limits

**Free Tier:**
- **Daily:** 14,400 requests/day
- **Per minute:** 10 requests/minute
- **Per model:** Varies (check console)

**Example calculation for tests:**
- 10 integration tests with 5 LLM calls each = 50 calls
- Can run: 14,400 / 50 = 288 test runs per day
- That's once every ~5 minutes for a full test suite

### Recommended Models

- **llama-3.3-70b-versatile** - Best quality, good speed
- **llama-3.1-8b-instant** - Fastest, lower quality
- **mixtral-8x7b-32768** - Good balance, long context

### Pros & Cons

✅ **Pros:**
- Free tier very generous (14,400 req/day)
- Extremely fast inference
- No local resources needed
- Good model selection
- Easy to set up

❌ **Cons:**
- Requires internet
- Rate limits (10 req/min)
- Data sent to cloud
- May have downtime

## Cost Comparison

### Development (1000 LLM calls/month)

| Provider | Cost | Notes |
|----------|------|-------|
| Ollama | **$0** | Free local inference |
| Groq | **$0** | Well within free tier |
| Anthropic | ~$50 | Using Claude Haiku |
| OpenAI | ~$20 | Using GPT-3.5 Turbo |

### CI/CD (5000 LLM calls/month)

| Provider | Cost | Notes |
|----------|------|-------|
| Groq | **$0** | 5000 calls = ~167/day (within 14,400 limit) |
| Ollama | N/A | Requires self-hosted runner |
| Anthropic | ~$250 | Using Claude Haiku |
| OpenAI | ~$100 | Using GPT-3.5 Turbo |

## Recommended Setup

### Local Development
**Use Ollama:**
```bash
# .env.test.local
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434
```

**Why:**
- Completely free
- Fast iteration
- No rate limits
- Privacy

### CI/CD Testing
**Use Groq:**
```bash
# .env.test.ci
LLM_PROVIDER=groq
LLM_API_KEY=${GROQ_API_KEY}  # From GitHub secrets
LLM_MODEL=llama-3.3-70b-versatile
```

**Why:**
- Free for typical CI/CD usage
- Fast inference
- No infrastructure needed
- Easy GitHub Actions integration

### Production
**Use Anthropic or OpenAI:**
```bash
# .env
LLM_PROVIDER=anthropic
LLM_API_KEY=${ANTHROPIC_API_KEY}
LLM_MODEL=claude-sonnet-4-20250514
```

**Why:**
- Best quality
- Reliable uptime
- Professional support
- Advanced features

## GitHub Actions Integration

### Example Workflow with Groq (Free)

```yaml
name: Integration Tests

on: [push, pull_request]

jobs:
  integration-tests:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install chromadb anthropic openai httpx pydantic pydantic-settings apscheduler python-dotenv pytest pytest-asyncio pytest-mock

      - name: Run integration tests
        env:
          LLM_API_KEY: ${{ secrets.GROQ_API_KEY }}
          LLM_PROVIDER: groq
          LLM_MODEL: llama-3.3-70b-versatile
        run: |
          pytest tests/integration/ -m integration -v
```

### Setting Up Secrets

1. Get Groq API key from https://console.groq.com
2. Go to your GitHub repository settings
3. Navigate to Secrets and variables → Actions
4. Add new secret: `GROQ_API_KEY`
5. Paste your Groq API key

## Rate Limit Handling

### Groq Rate Limits

If you hit Groq's rate limits (10 req/min), you'll see:
```
Error: Rate limit exceeded. Please try again later.
```

**Solutions:**

1. **Add retry logic** (already built into LLMClient base class):
   ```python
   max_retries=3  # Will auto-retry with backoff
   ```

2. **Reduce test concurrency:**
   ```bash
   pytest tests/integration/ -n 1  # Run sequentially
   ```

3. **Use pytest-xdist with delays:**
   ```bash
   pytest tests/integration/ -n 2 --dist loadscope
   ```

4. **Mark slow tests and run separately:**
   ```python
   @pytest.mark.slow
   @pytest.mark.llm
   async def test_large_batch(...):
       # This test makes many LLM calls
       pass
   ```

   Then run fast tests first:
   ```bash
   pytest tests/integration/ -m "integration and not slow"
   ```

## Model Quality Comparison

Based on testing with conflict detection tasks:

| Model | Provider | Quality | Speed | Cost |
|-------|----------|---------|-------|------|
| claude-sonnet-4 | Anthropic | ⭐⭐⭐⭐⭐ | Medium | $$$ |
| llama-3.3-70b | Groq | ⭐⭐⭐⭐ | Very Fast | Free |
| gpt-4 | OpenAI | ⭐⭐⭐⭐⭐ | Slow | $$$$ |
| llama3.1 (local) | Ollama | ⭐⭐⭐ | Fast | Free |
| mixtral-8x7b | Groq | ⭐⭐⭐⭐ | Very Fast | Free |

## Troubleshooting

### Ollama Connection Issues

**Problem:** `ConnectionError: Cannot connect to Ollama`

**Solution:**
```bash
# Make sure Ollama is running
ollama serve

# Check if it's responding
curl http://localhost:11434/api/tags
```

### Groq API Key Issues

**Problem:** `401 Unauthorized`

**Solution:**
1. Verify API key is correct
2. Check key hasn't expired
3. Ensure key is properly set in environment:
   ```bash
   export LLM_API_KEY="gsk_..."
   echo $LLM_API_KEY  # Verify it's set
   ```

### Groq Rate Limit

**Problem:** `429 Too Many Requests`

**Solution:**
- Wait 1 minute before retrying
- Reduce test frequency
- Consider upgrading to Groq Pro (if needed)

## Summary

**For 99% of use cases, use this setup:**

- **Development:** Ollama (local, free, unlimited)
- **CI/CD:** Groq (cloud, free tier, 14k req/day)
- **Production:** Anthropic or OpenAI (paid, best quality)

This gives you:
- ✅ $0 cost for development and testing
- ✅ Fast iteration
- ✅ No vendor lock-in
- ✅ Easy scaling to production
