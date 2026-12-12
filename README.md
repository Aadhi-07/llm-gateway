# LLM Gateway

An OpenAI-compatible LLM gateway built with Python 3.12, FastAPI, and `httpx`.

## Step 1: Skeleton
- FastAPI service with `/health` and `/v1/chat/completions` Pydantic schemas (`app/main.py`, `app/schemas.py`, `app/config.py`)
- Minimal non-root `Dockerfile` and `pytest` setup

## Step 2: Gemini Provider via OpenAI-Compatible Endpoint (Non-Streaming)

**Why this exists:**
Instead of hardcoding mock replies or tying FastAPI routes to a vendor-specific SDK, Step 2 introduces a `Provider` abstraction (`app/providers/base.py`) and a direct `httpx.AsyncClient` implementation (`app/providers/gemini_provider.py`). Because `GeminiProvider` uses the standard OpenAI `/chat/completions` HTTP contract against `GEMINI_BASE_URL`, adding OpenAI, Groq, or other OpenAI-compatible backends later is just another instance with different settings.

## Step 3: Streaming via SSE

**Why streaming works this way:**
LLMs generate tokens one at a time, so streaming over Server-Sent Events (`text/event-stream`) lowers perceived latency (`time_to_first_chunk_ms`) without buffering the full answer in memory. Before returning `StreamingResponse`, the gateway pulls the first chunk so pre-stream failures (like 401 or 429) still return standard JSON error codes; once streaming starts, HTTP 200 headers are already sent, so mid-stream drops emit one final SSE error event followed by `data: [DONE]`. Setting `Cache-Control: no-cache` and `X-Accel-Buffering: no` prevents reverse proxies (Caddy/nginx) from holding chunks back.

### Configuration
Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:
```bash
cp .env.example .env
```

### Run Tests (Mocked)
```bash
.venv/bin/pytest
```

### Verify with the Official OpenAI SDK (Dev-Only)
```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/sdk_check.py --model gemini-3.5-flash-lite
```
