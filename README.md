# LLM Gateway

An OpenAI-compatible LLM gateway built with Python 3.12, FastAPI, and `httpx`.

## Step 1: Skeleton
- FastAPI service with `/health` and `/v1/chat/completions` Pydantic schemas (`app/main.py`, `app/schemas.py`, `app/config.py`)
- Minimal non-root `Dockerfile` and `pytest` setup

## Step 2: Gemini Provider via OpenAI-Compatible Endpoint (Non-Streaming)

**Why this exists:**
Instead of hardcoding mock replies or tying FastAPI routes to a vendor-specific SDK, Step 2 introduces a `Provider` abstraction (`app/providers/base.py`) and a direct `httpx.AsyncClient` implementation (`app/providers/gemini_provider.py`). Because `GeminiProvider` uses the standard OpenAI `/chat/completions` HTTP contract against `GEMINI_BASE_URL`, adding OpenAI, Groq, or other OpenAI-compatible backends later is just another instance with different settings.

### Configuration
Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:
```bash
cp .env.example .env
```

### Run Tests (Mocked)
```bash
.venv/bin/pytest
```
