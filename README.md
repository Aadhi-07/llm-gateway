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

## Step 5: Resilience in the Router

**Why each mechanism exists:**
- **Retries with exponential backoff + jitter (`MAX_RETRIES`, `BACKOFF_BASE_SECONDS`, `BACKOFF_MAX_SECONDS`)**: Absorbs brief network blips, 5xx errors, and 429 rate limits (respecting `Retry-After`, capped at 5s) without thundering-herd retries, while skipping retries immediately on 400/401/403/404 and quota exhaustion (`insufficient_quota` / `credit_balance_exhausted`).
- **Circuit breaker (`app/circuit_breaker.py`, `CB_FAILURE_THRESHOLD`, `CB_COOLDOWN_SECONDS`)**: Stops hammering a down provider after consecutive retryable failures (`CLOSED` → `OPEN`), then lets one probe request through after cooldown (`HALF_OPEN`) to recover automatically.
- **Cross-provider fallback (`PROVIDER_ORDER`)**: Automatically fails over from `gemini` to `ollama` when the primary fails or its circuit is open (unless pinned with `X-Gateway-Provider`), returning `X-Gateway-Provider-Used` and `X-Gateway-Fallback` headers—or `503` if all providers fail.
- **Total request timeout budget (`TOTAL_TIMEOUT_SECONDS`)**: Caps combined retries and fallbacks so a client never waits indefinitely.

## Step 6: Structured JSON Logging & Request IDs

**Why this exists:**
Every log line is emitted as one JSON object with an automatic `request_id` (validated from `X-Request-ID` or generated as a UUID) and secret redaction, so any request can be traced end-to-end and later fed into usage/cost tracking.

### How to Read the Logs (`jq`)
1. **Find slow requests (`latency_ms > 2000`):**
```bash
jq 'select(.event == "request_completed" and .latency_ms > 2000)' gateway.log
```
2. **Find fallback requests:**
```bash
jq 'select(.event == "request_completed" and .fallback_used == true)' gateway.log
```
3. **Follow one `request_id` across all attempts, circuit transitions, and summary:**
```bash
jq 'select(.request_id == "YOUR_REQUEST_ID")' gateway.log
```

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

## Step 7: Deployment Files & CI

**Why Caddy sits in front:**
Caddy (`caddy:2` in `docker-compose.yml`) automatically obtains and renews Let's Encrypt HTTPS certificates for your `DOMAIN` (or uses a local CA when `DOMAIN=localhost`), enforces basic security headers, and isolates the FastAPI container from direct internet traffic. Setting `flush_interval -1` in `Caddyfile` is required so Caddy immediately flushes every SSE token chunk instead of buffering the stream.

### Deploying to a VM
1. **Install Docker & Compose** on the VM (Ubuntu/Debian example):
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker "$USER"
   ```
2. **Clone the repository and configure `.env`:**
   ```bash
   git clone <your-repo-url> llm-gateway && cd llm-gateway
   cp .env.example .env
   ```
   Edit `.env` and set:
   - `DOMAIN=gateway.yourdomain.com`
   - `GEMINI_API_KEY=<your-key>`
   - `GATEWAY_API_KEY=<strong-random-shared-key>` (protects `/v1/*` from public quota abuse)
   - `PROVIDER_ORDER=gemini` (if Ollama is not installed on the VM)
3. **Configure DNS & firewall:** Point an `A` record for `DOMAIN` to the VM's public IP and open TCP ports `80` and `443` (keep port `8000` closed externally).
4. **Start the stack:**
   ```bash
   docker compose up -d --build
   ```
5. **Run a smoke check:**
   ```bash
   BASE_URL=https://gateway.yourdomain.com GATEWAY_API_KEY=<your-key> make smoke
   ```
6. **View logs:**
   ```bash
   docker compose logs -f gateway
   ```
7. **Update to a new version:**
   ```bash
   git pull && docker compose up -d --build
   ```
8. **Rollback to the previous commit:**
   ```bash
   git checkout HEAD~1 && docker compose up -d --build
   ```

### InstaBox deploy

InstaBox publishes a container port as its own HTTPS URL, so Caddy is not needed. `docker-compose.instabox.yml` runs only the `gateway` service on port `8000` and sets `REQUIRE_GATEWAY_API_KEY=true` so the app refuses to start without authentication.

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url> llm-gateway && cd llm-gateway
   ```
2. **Create `.env`:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set:
   - `GEMINI_API_KEY=<your-gemini-api-key>`
   - `GATEWAY_API_KEY=<strong-random-shared-key>` (required; startup fails if unset or blank)
   - `PROVIDER_ORDER=gemini` (no Ollama on the InstaBox machine)
3. **Build and start the gateway:**
   ```bash
   docker compose -f docker-compose.instabox.yml up -d --build
   ```
4. **Publish port `8000`** in InstaBox to expose the container as an HTTPS URL (referred to below as `https://<your-instabox-url>`).
5. **Test `/health`:**
   ```bash
   curl -fsS https://<your-instabox-url>/health
   ```
6. **Test a chat call with the gateway key:**
   ```bash
   curl -fsS https://<your-instabox-url>/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer <your-gateway-key>" \
     -d '{"model":"gemini-3.5-flash-lite","messages":[{"role":"user","content":"Say ok in one word."}]}'
   ```
7. **Test streaming with `curl -N`:**
   ```bash
   curl -N -fsS https://<your-instabox-url>/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer <your-gateway-key>" \
     -d '{"model":"gemini-3.5-flash-lite","stream":true,"messages":[{"role":"user","content":"Count from 1 to 5."}]}'
   ```

## Stage 2a: Postgres, Per-Tenant API Keys, and Admin API

### How API Keys Work and Why They're Hashed

- Every `/v1/*` request requires `Authorization: Bearer <key>`.
- Keys are generated with `"gw_" + secrets.token_urlsafe(32)` (256 bits of CSPRNG entropy).
- **Only a SHA-256 hash** (`key_hash`) and the **first 8 characters** (`key_prefix`, e.g. `gw_AbCdE`) are stored in Postgres (`api_keys`). Because keys have 256 bits of random entropy rather than low-entropy user passwords, SHA-256 resists offline brute-force while keeping per-request auth fast.
- The plaintext key is returned **once** at creation (`POST /admin/tenants/{id}/keys`) and can never be retrieved again.
- Incoming Bearer tokens are hashed, looked up against non-revoked keys for enabled tenants, and verified with constant-time `hmac.compare_digest`. Unknown, revoked, and disabled-tenant keys all return the exact same `401` OpenAI-style error JSON.
- `last_used_at` is updated in the background at most once every 60 seconds per key, and `usage_logs` rows are inserted in the background so DB writes never add latency or fail user requests.

### Admin API (`/admin/*`)

Protected by `Authorization: Bearer $ADMIN_API_KEY` (constant-time compare). If `ADMIN_API_KEY` is unset, all `/admin/*` endpoints are disabled and return `404`.

| Method & Path | Request Body / Query | Description |
| --- | --- | --- |
| `POST /admin/tenants` | `{"name": "acme"}` | Create a tenant (`201`) |
| `GET /admin/tenants` | — | List tenants with `active_key_count` |
| `GET /admin/tenants/{id}` | — | Show tenant details, effective limits, and overrides |
| `PATCH /admin/tenants/{id}/limits` | `{"rpm_limit": 60, "monthly_budget_usd": 25.0}` | Set per-tenant limits/budget (`null` resets to defaults) |
| `POST /admin/tenants/{id}/keys` | `{"label": "prod"}` | Issue a key; returns full `key` once (`201`) |
| `DELETE /admin/keys/{id}` | — | Revoke a key (`revoked_at`, idempotent) |
| `POST /admin/tenants/{id}/disable` | — | Disable a tenant (`disabled_at`, idempotent) |
| `GET /admin/tenants/{id}/usage` | `?days=30` (`1..90`) | Daily requests, errors, `rate_limited_count`, tokens, `cost_usd`, and `estimated_count` |
| `GET /admin/usage/summary` | `?days=7` (`1..90`) | Top tenants by cost and requests, `p95_latency_ms`, `error_rate`, `fallback_rate` |
| `PUT /admin/prices` | `{"provider": "gemini", "model": "...", "input_per_million": 0.1, "output_per_million": 0.4}` | Create or update effective model pricing |

### Helper Script & Legacy Cutover

Issue a key for a tenant via curl:
```bash
ADMIN_API_KEY=<your-admin-key> ./scripts/create_tenant_key.sh acme prod-cli
```

To migrate from the Stage 1 single shared `GATEWAY_API_KEY` without downtime, set `LEGACY_SHARED_KEY_ENABLED=true` temporarily (the gateway logs a `WARNING` on startup), issue per-tenant keys, then remove `LEGACY_SHARED_KEY_ENABLED` and `GATEWAY_API_KEY`.

### Database Backups

Run `pg_dump` into `./backups` (git-ignored):
```bash
./scripts/backup_db.sh
# Or for InstaBox compose:
COMPOSE_FILE=docker-compose.instabox.yml ./scripts/backup_db.sh
```
> **InstaBox durability note:** The free InstaBox machine can lose container/volume state unexpectedly. Copy `./backups/*.sql.gz` off the machine regularly.

## Stage 2b: Per-Tenant Rate Limits & Quotas (Redis)

### How Limits Work and Why a Token Bucket

Every `/v1/*` request passes through three checks in order after authentication and before routing:

1. **Concurrency cap (`INCR`/`DECR` + safety TTL):** Limits active in-flight requests (including open SSE streams) per tenant. Slots are released in a `finally` block on completion, upstream error, or stream disconnect, and a safety TTL prevents a crashed worker from permanently locking a tenant.
2. **Requests-per-minute (`token bucket` via one atomic Redis Lua script):** Unlike fixed-minute windows (which let a caller send `2 × RPM` across a `:59` / `:00` boundary), a token bucket caps burst size at `rpm_limit` while refilling smoothly at `rpm_limit / 60` tokens/second using Redis's own `TIME` clock. Running the check/refill/decrement in one Lua script keeps concurrent requests atomic across workers.
3. **Daily request quota (`INCR` with 48h expiry, UTC date key):** Protects upstream Gemini daily free/paid quotas. Because concurrency and RPM run first, rejected requests never consume the daily quota and never trip provider circuit breakers.

If Redis fails or times out (>200 ms), `RATE_LIMIT_FAIL_MODE=open` (default) logs a `WARNING` and allows traffic through; `RATE_LIMIT_FAIL_MODE=closed` returns `503`.

### Response Headers & 429 Body

Every `/v1/*` response includes:
- `X-RateLimit-Limit`: Tenant's effective RPM limit
- `X-RateLimit-Remaining`: Whole tokens remaining in the bucket
- `X-RateLimit-Reset`: Seconds until the bucket refills to full capacity
- `X-Quota-Remaining-Day`: Remaining daily requests for the current UTC day

Rejections return `429` with `Retry-After` (seconds) and an OpenAI-style error body (`code` is `"too_many_concurrent_requests"`, `"rate_limit_exceeded"`, or `"quota_exceeded"`):

```json
{
  "error": {
    "message": "Rate limit exceeded. Please retry later.",
    "type": "rate_limit_error",
    "code": "rate_limit_exceeded"
  }
}
```

### Default Limits

| Setting | Default | Description |
| --- | --- | --- |
| `DEFAULT_RPM_LIMIT` | `30` | Token bucket capacity & refill rate (`rpm / 60` req/s) |
| `DEFAULT_DAILY_REQUEST_QUOTA` | `500` | Max accepted `/v1` requests per tenant per UTC day |
| `DEFAULT_MAX_CONCURRENT` | `3` | Max simultaneous in-flight / streaming requests per tenant |
| `RATE_LIMIT_FAIL_MODE` | `open` | Behavior on Redis outage/timeout (`open` or `closed`) |

## Stage 2c: Token Metering & Cost Tracking

### How Token Counts and Costs Are Computed

- **OpenAI-compatible streams (`GeminiProvider`):** Always sends `stream_options: {"include_usage": true}` upstream so real token counts are captured from the final usage chunk, while stripping that usage chunk from the downstream client response unless the client itself requested `stream_options.include_usage`. (Verify real upstream behavior with `scripts/check_stream_usage.py`.)
- **Ollama (`OllamaProvider`):** Maps `prompt_eval_count` and `eval_count` on both non-streaming responses and the final streaming NDJSON object (`done: true`).
- **Estimate fallback (`usage_source = "estimated"`):** Whenever an upstream response omits token usage (or a stream drops before the final usage chunk), tokens are estimated as `ceil(chars / 4)` for both prompt messages and streamed completion characters without logging message contents. Estimated counts are approximate (~4 English chars/token) and flagged in `usage_logs.usage_source` and `estimated_count` so billing reviews can distinguish them from `"provider"` counts.
- **Cost & price versioning:** At write time, `usage_logs.cost_usd` is computed as `(prompt_tokens * input_per_million + completion_tokens * output_per_million) / 1e6` from the `model_prices` row active on that UTC date, and `usage_logs.price_version` records the `model_prices.id`. Migration #3 seeds `0.00` placeholder rows—set real Gemini rates with `PUT /admin/prices`. Unpriced models leave `cost_usd` as `null` and log one `WARNING` per model per hour. Cost is kept internal and never exposed in response headers.
- **Daily rollups & budget guardrail:** A background task updates today's `daily_usage` row every 5 minutes (use `scripts/rebuild_daily_usage.py` to rebuild any past UTC day). Optional `tenants.monthly_budget_usd` checks `daily_usage` plus today's `usage_logs` total and returns `429` (`code: "budget_exceeded"`) when reached (failing open with a `WARNING` if the lookup fails).
