# LLM Gateway

An OpenAI-compatible LLM gateway built with Python 3.12, FastAPI, and `httpx`.

## Step 1: Skeleton
- FastAPI service with `/health` and `/v1/chat/completions` Pydantic schemas (`app/main.py`, `app/schemas.py`, `app/config.py`)
- Minimal non-root `Dockerfile` and `pytest` setup

## Step 2: OpenAI Provider (Non-Streaming)

**Why this exists:**
Instead of hardcoding mock replies or tying FastAPI routes directly to the OpenAI SDK, Step 2 introduces a `Provider` abstraction (`app/providers/base.py`) and a direct `httpx.AsyncClient` implementation (`app/providers/openai_provider.py`). This keeps the actual HTTP call, timeouts, and error translation visible while allowing tests to swap in fake providers via FastAPI dependency injection and preparing the gateway for streaming and extra providers in later steps.

### Configuration
Copy `.env.example` to `.env` and set your `OPENAI_API_KEY`:
```bash
cp .env.example .env
```

### Run Tests (Mocked)
```bash
.venv/bin/pytest
```
