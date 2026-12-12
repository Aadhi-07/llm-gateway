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

## Step 4: Provider Registry & Ollama Adapter

**Why the adapter pattern exists:**
Not every LLM backend speaks OpenAI's JSON/SSE format. `OllamaProvider` (`app/providers/ollama.py`) wraps Ollama's native `/api/chat` endpoint behind the same `Provider` interface, translating OpenAI payloads in and converting Ollama's JSON/NDJSON responses back out. Registering providers in `app/providers/registry.py` lets the gateway route to any backend (via `DEFAULT_PROVIDER` or `X-Gateway-Provider` for testing) without touching route code.

### OpenAI ↔ Ollama Field Mapping

| OpenAI Field | Ollama `/api/chat` Field | Notes |
| --- | --- | --- |
| `model` (ignored) | `model` (`OLLAMA_MODEL`) | Always uses `OLLAMA_MODEL` from config (e.g. `llama3.2:1b`) |
| `messages` | `messages` | Forwarded as `[{role, content}]` |
| `temperature` | `options.temperature` | Set only when provided |
| `max_tokens` | `options.num_predict` | Set only when provided |
| `top_p` | `options.top_p` | Set only when provided |
| `stream` | `stream` | `false` for JSON, `true` for NDJSON → SSE |
| `choices[0].message` | `message` | Mapped back to `ChatMessage` |
| `choices[0].finish_reason` | `done` / `done_reason` | Mapped to `"stop"` or `"length"` |
| `usage.prompt_tokens` | `prompt_eval_count` | Defaults to `0` if omitted |
| `usage.completion_tokens` | `eval_count` | Defaults to `0` if omitted |

> **Docker host networking note:** When running the gateway inside Docker while Ollama runs on the host, set `OLLAMA_BASE_URL=http://host.docker.internal:11434` and pass `--add-host=host.docker.internal:host-gateway` (or `extra_hosts: ["host.docker.internal:host-gateway"]` in `docker-compose.yml`).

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
